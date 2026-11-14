"""Lower static mask projections and short rowwise normalizations."""

from .concat_rules import build_concat, join_tiles
from .fp32_contraction import build_fp32_contraction
from .tcl_layout import _strides


def lower_mask_projections(exported, *, working_set_bytes):
    """Tile the spatial output of an explicit BQC × BCHW contraction."""
    import torch
    from torch.fx.node import map_arg

    aten = torch.ops.aten
    graph = exported.graph
    changes = []
    for node in list(graph.nodes):
        if (node.target != aten.einsum.default or not 2 <= len(node.args) <= 3
                or set(node.kwargs) - {'path'}
                or not isinstance(node.args[0], str)):
            continue
        equation = node.args[0].replace(' ', '')
        if equation not in ('bqc,bchw->bqhw', 'bqc,chw->bqhw'):
            continue
        operands = node.args[1]
        if (not isinstance(operands, (tuple, list)) or len(operands) != 2
                or not all(isinstance(op, torch.fx.Node) for op in operands)):
            continue
        left, right = operands
        a, b, out = [op.meta.get('val') for op in (left, right, node)]
        if not all(isinstance(v, torch.Tensor) and v.layout == torch.strided
                   and v.dtype == torch.float32 and v.device.type == 'cpu'
                   and not v.requires_grad and all(type(d) is int and d > 0 for d in v.shape)
                   for v in (a, b, out)):
            continue
        shared_image = equation == 'bqc,chw->bqhw'
        if (a.ndim != 3 or b.ndim != (3 if shared_image else 4)
                or (not shared_image and a.shape[0] != b.shape[0]) or a.shape[-1] != b.shape[-3]):
            continue
        batch, queries, channels = a.shape
        height, width = b.shape[-2:]
        pixels = height * width
        if (tuple(out.shape) != (batch, queries, height, width)
                or not out.is_contiguous()
                or (tuple(out.stride()) != _strides(out.shape)
                    and any(user.op == 'output' for user in node.users))
                or max(v.numel() for v in (a, b, out)) * 4 > 128 << 20):
            continue

        def spec(shape):
            return {'shape': shape, 'stride': _strides(shape), 'dtype': 'float32'}

        # Place pixels on the leading output axis. This lets large result
        # slabs concatenate as dense copies without dividing the channel sum.
        rows = min(512, 1 << (pixels - 1).bit_length())
        query_extent = 1 << (queries - 1).bit_length()
        while rows:
            try:
                build_fp32_contraction([spec((rows, channels)), spec((channels, query_extent))],
                                       working_set_bytes=working_set_bytes)
                break
            except ValueError:
                rows //= 2
        if not rows or (pixels + rows - 1) // rows > 1024:
            continue
        try:
            def admit_join(parts):
                build_concat([spec((size, queries)) for size in parts], {'dim': 0})
                return sum(parts)
            join_tiles([min(rows, pixels - start) for start in range(0, pixels, rows)], admit_join)
            if batch > 1:
                build_concat([spec((1, queries, height, width))] * batch, {'dim': 0})
        except ValueError:
            continue

        def emit(target, *args, **kwargs):
            result = graph.call_function(target, args, kwargs)
            result.meta = {key: val for key, val in node.meta.items() if key not in ('val', 'tensor_meta')}
            result.meta['val'] = target(*map_arg(args, lambda arg: arg.meta['val']), **kwargs)
            return result

        def dense(value):
            if value.meta['val'].is_contiguous(memory_format=torch.contiguous_format):
                return value
            return emit(aten.clone.default, value, memory_format=torch.contiguous_format)

        with graph.inserting_before(node):
            images = []
            for index in range(batch):
                query = dense(emit(aten.select.int, left, 0, index))
                if query_extent != queries:
                    query = emit(aten.constant_pad_nd.default, query, [0, 0, 0, query_extent - queries], 0.)
                query = dense(emit(aten.transpose.int, query, 0, 1))
                image = right if shared_image else emit(aten.select.int, right, 0, index)
                image = dense(emit(aten.permute.default, image, [1, 2, 0]))
                image = emit(aten.view.default, image, [pixels, channels])
                parts = []
                for start in range(0, pixels, rows):
                    size = min(rows, pixels - start)
                    part = emit(aten.slice.Tensor, image, 0, start, start + size)
                    if size < rows:
                        part = emit(aten.constant_pad_nd.default, part, [0, 0, 0, rows - size], 0.)
                    part = emit(aten.mm.default, part, query)
                    if size < rows:
                        part = emit(aten.slice.Tensor, part, 0, 0, size)
                    if queries != query_extent:
                        part = dense(emit(aten.slice.Tensor, part, 1, 0, queries))
                    parts.append(part)
                image = join_tiles(parts, lambda slabs: emit(aten.cat.default, slabs, 0))
                image = dense(emit(aten.transpose.int, image, 0, 1))
                images.append(emit(aten.view.default, image, [1, queries, height, width]))
            replacement = join_tiles(images, lambda slabs: emit(aten.cat.default, slabs, 0))
        node.target, node.args, node.kwargs = replacement.target, replacement.args, replacement.kwargs
        node.meta = dict(replacement.meta)
        graph.erase_node(replacement)
        changes.append({'node': node.name, 'pixel_tile': rows, 'queries': queries})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes


def lower_short_ordered_norms(exported):
    """Pad only the independent row axis of one-output FP32 LayerNorm."""
    from math import prod
    import torch

    graph = exported.graph
    aten = torch.ops.aten
    changes = []
    for node in list(graph.nodes):
        if node.target != aten.layer_norm.default or not 4 <= len(node.args) <= 6 or node.kwargs:
            continue
        x, normalized, weight, bias, *options = node.args
        if not all(isinstance(op, torch.fx.Node) for op in (x, weight, bias)):
            continue
        tensors = [op.meta.get('val') for op in (x, weight, bias, node)]
        if not all(isinstance(v, torch.Tensor) and v.dtype == torch.float32 and v.is_contiguous()
                   and v.device.type == 'cpu' and not v.requires_grad
                   and all(type(d) is int and d > 0 for d in v.shape) for v in tensors):
            continue
        shape = tuple(tensors[0].shape)
        if (not 2 <= len(shape) <= 5 or not isinstance(normalized, (list, tuple))
                or tuple(normalized) != shape[-1:] or tuple(tensors[-1].shape) != shape
                or any(tuple(v.shape) != shape[-1:] for v in tensors[1:3])):
            continue
        rows, width = prod(shape[:-1]), shape[-1]
        if not 1 <= rows < 32 or not 128 <= width <= 1024 or width % 128:
            continue
        if ((options and (type(options[0]) not in (int, float) or options[0] != 1e-5))
                or (len(options) == 2 and type(options[1]) is not bool)
                or tuple(tensors[-1].stride()) != _strides(shape)):
            continue

        def emit(target, args, value):
            result = graph.call_function(target, args)
            result.meta = {key: val for key, val in node.meta.items() if key not in ('val', 'tensor_meta')}
            result.meta['val'] = value
            return result

        with graph.inserting_before(node):
            flat = emit(aten.view.default, (x, [rows, width]), tensors[0].view(rows, width))
            pad = [0, 0, 0, 32 - rows]
            padded = emit(aten.constant_pad_nd.default, (flat, pad, 0.),
                          aten.constant_pad_nd.default(flat.meta['val'], pad, 0.))
            norm = emit(aten.layer_norm.default, (padded, normalized, weight, bias, *options),
                        aten.layer_norm.default(padded.meta['val'], normalized, *tensors[1:3], *options))
            cropped = emit(aten.slice.Tensor, (norm, 0, 0, rows), norm.meta['val'][:rows])
        node.target, node.args = aten.view.default, (cropped, list(shape))
        changes.append(node.name)
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes
