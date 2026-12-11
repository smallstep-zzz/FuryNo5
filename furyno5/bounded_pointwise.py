"""Lower independent dense pointwise operations into bounded slabs."""
from math import prod

from .concat_rules import build_concat
from .pointwise_rules import TARGETS, build_pointwise, pointwise_request
from .tcl_layout import _strides


def lower_large_pointwise(exported):
    import torch
    from torch.fx.node import map_arg

    aten = torch.ops.aten
    graph = exported.graph
    lowered = []
    for node in list(graph.nodes):
        operation = TARGETS.get(str(node.target))
        if operation not in ('cast', 'relu', 'gelu', 'neg', 'rsqrt', 'silu', 'sigmoid', 'add', 'sub', 'mul', 'div',
                             'clamp', 'abs', 'sign', 'rsub'):
            continue
        try:
            operands, attrs = pointwise_request(node)
        except (TypeError, KeyError, ValueError):
            continue
        if not operands or not all(isinstance(operand, torch.fx.Node) for operand in operands):
            continue
        values = [operand.meta.get('val') for operand in operands]
        y = node.meta.get('val')
        if not all(isinstance(t, torch.Tensor) and t.device.type == 'cpu'
                   and t.layout == torch.strided and t.is_contiguous() and not t.requires_grad
                   and t.dtype in (torch.bfloat16, torch.float32)
                   and all(type(d) is int and d > 0 for d in t.shape) for t in (*values, y)):
            continue
        bytes_per_element = 4 * (len(values) + 1)
        if (not y.ndim or tuple(y.stride()) != _strides(y.shape)
                or any(value.shape != y.shape for value in values) or y.numel() * bytes_per_element <= 128 << 20):
            continue
        # Constrain the cast/activation itself and the separate dense transport.
        # Use 1-D slabs to cover singleton or very wide rows without rounding.
        elements = prod(y.shape)
        # 4096-aligned: tcc rejects the joining concat for unaligned slabs (2796202 x5 BF16,
        # "BridgeTacticFailure") and compiles the same join at 2793472 or 2795520.
        slab = (32 << 20) // bytes_per_element // 4096 * 4096
        dtypes = [str(value.dtype).removeprefix('torch.') for value in values]
        def spec(shape, kind):
            return {'shape': shape, 'stride': _strides(shape), 'dtype': kind}

        sizes = [min(slab, elements - start) for start in range(0, elements, slab)]
        out_type = str(y.dtype).removeprefix('torch.')
        try:
            for size in set(sizes):
                build_pointwise(operation, [spec((size,), dtype) for dtype in dtypes], attrs)
            build_concat([spec((size,), out_type) for size in sizes], {'dim': 0})
        except ValueError:
            continue

        def emit(target, *args, **kwargs):
            value = target(*map_arg(args, lambda arg: arg.meta['val']), **kwargs)
            result = graph.call_function(target, args, kwargs)
            result.meta = {key: item for key, item in node.meta.items() if key not in ('val', 'tensor_meta')}
            result.meta['val'] = value
            return result

        with graph.inserting_before(node):
            flat = [emit(aten.view.default, operand, [elements]) for operand in operands]
            pieces = []
            for start in range(0, elements, slab):
                end = min(start + slab, elements)
                parts = [emit(aten.slice.Tensor, value, 0, start, end) for value in flat]
                pieces.append(emit(node.target, *parts, *node.args[len(operands):], **node.kwargs))
            joined = emit(aten.cat.default, pieces, 0)
        node.target = aten.view.default
        node.args = (joined, list(y.shape))
        node.kwargs = {}
        lowered.append({'node': node.name, 'operation': operation, 'slabs': len(sizes)})
    if lowered:
        graph.lint()
        exported.graph_module.recompile()
    return lowered
