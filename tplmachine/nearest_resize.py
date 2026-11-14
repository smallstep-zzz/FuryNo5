"""Recognize standard nearest-neighbor resize as static spatial repeats."""

from math import isfinite, prod

from .tcl_layout import _strides, build_layout


_TARGET_GEOMETRY = {
    f'aten.upsample_nearest{dimensions}d.{overload}': (dimensions, overload)
    for dimensions in (1, 2, 3)
    for overload in ('default', 'vec')
}
_DEFAULT_SCALES = {
    1: ('scales',),
    2: ('scales_h', 'scales_w'),
    3: ('scales_d', 'scales_h', 'scales_w'),
}
TARGETS = frozenset(_TARGET_GEOMETRY)
_SLAB_BYTES = 64 << 20
_OUTPUT_BYTES = 128 << 20


def _nearest_resize_geometry(node, *, channels_last=False):
    """Prove that standard nearest-neighbor semantics are exact spatial repeats."""
    import torch

    dimensions, overload = _TARGET_GEOMETRY[str(node.target)]
    scale_names = ('scale_factors',) if overload == 'vec' else _DEFAULT_SCALES[dimensions]
    names = ('output_size', *scale_names)
    positional = dict(zip(names, node.args[1:]))
    if (not 1 <= len(node.args) <= 1 + len(names) or set(node.kwargs) - set(names)
            or positional.keys() & node.kwargs.keys()
            or not isinstance(node.args[0], torch.fx.Node)):
        raise ValueError('nearest resize requires one tensor and static size or scale attributes')
    attrs = positional | dict(node.kwargs)
    source = node.args[0]
    before, after = source.meta.get('val'), node.meta.get('val')
    if not all(isinstance(value, torch.Tensor) and value.layout == torch.strided
               and value.device.type == 'cpu' and not value.requires_grad
               and (value.is_contiguous(memory_format=torch.channels_last)
                    if channels_last and dimensions == 2 else value.is_contiguous())
               and value.ndim == dimensions + 2
               and all(type(size) is int and size > 0 for size in value.shape)
               for value in (before, after)):
        raise ValueError('nearest resize requires positive dense static input and output tensors')
    if (before.dtype not in (torch.bfloat16, torch.float32) or before.dtype != after.dtype
            or before.shape[:2] != after.shape[:2]):
        raise ValueError('nearest resize preserves BF16/FP32 dtype and batch/channel axes')

    requested = attrs.get('output_size')
    scales = attrs.get('scale_factors') if overload == 'vec' else tuple(attrs.get(k) for k in scale_names)
    if scales is None:
        scales = (None,) * dimensions
    if not isinstance(scales, (list, tuple)) or len(scales) != dimensions:
        raise ValueError('nearest resize requires one static scale per spatial axis')
    if (requested is None and (overload == 'default' or any(scale is None for scale in scales))
            or overload == 'vec' and requested is not None and attrs.get('scale_factors') is not None):
        raise ValueError('nearest resize needs an output size or a complete scale vector')
    if requested is not None and (not isinstance(requested, (list, tuple))
                                  or any(type(n) is not int for n in requested)
                                  or tuple(requested) != tuple(after.shape[-dimensions:])):
        raise ValueError('nearest resize output size differs from captured metadata')
    operations = []
    for axis, (length, target, scale) in enumerate(
            zip(before.shape[2:], after.shape[2:], scales), start=2):
        repeat, remainder = divmod(target, length)
        if (repeat < 1 or remainder or scale is not None and
                (type(scale) not in (float, int) or not isfinite(scale) or scale != repeat)):
            raise ValueError('nearest resize requires exact positive integer spatial repeats')
        if repeat > 1:
            operations.append({'op': 'repeat_interleave', 'dim': axis, 'repeats': repeat})
    return source, operations


def lower_channels_last_nearest_resize(exported):
    """Keep a channels-last resize in dense NHWC while repeating H and W."""
    import torch
    from torch.fx.node import map_arg

    graph = exported.graph
    aten = torch.ops.aten
    changes = []
    for node in list(graph.nodes):
        if str(node.target) not in TARGETS or _TARGET_GEOMETRY[str(node.target)][0] != 2:
            continue
        try:
            source, operations = _nearest_resize_geometry(node, channels_last=True)
        except ValueError:
            continue
        if source.meta['val'].is_contiguous() or node.meta['val'].is_contiguous():
            continue
        expected = node.meta['val']
        if expected.numel() * expected.element_size() > _SLAB_BYTES or not operations:
            continue

        def emit(target, *args):
            result = graph.call_function(target, args)
            result.meta = {key: val for key, val in node.meta.items() if key not in ('val', 'tensor_meta')}
            result.meta['val'] = target(*map_arg(args, lambda arg: arg.meta['val']))
            return result

        with graph.inserting_before(node):
            # Spatial lowering may already expose a dense NHWC producer. Read
            # it directly so a shared NCHW view does not become an EDF input.
            if (source.target == aten.permute.default and len(source.args) == 2 and not source.kwargs
                    and isinstance(source.args[0], torch.fx.Node)
                    and isinstance(source.args[1], (list, tuple)) and tuple(source.args[1]) == (0, 3, 1, 2)):
                image = source.args[0]
            else:
                image = emit(aten.permute.default, source, [0, 2, 3, 1])
            for operation in operations:
                image = emit(aten.repeat_interleave.self_int, image, operation['repeats'], operation['dim'] - 1)
        # Preserve the original FX node name and channel stride for its users.
        node.target, node.args, node.kwargs = aten.permute.default, (image, [0, 3, 1, 2]), {}
        change = {'node': node.name, 'layout': 'channels_last'}
        users = list(node.users)
        # The FPN adds the resized feature to a dense NCHW feature. Fold the
        # final pack into the resize layout region before that value boundary.
        if users and all(user.target == aten.add.Tensor and len(user.args) == 2
                         and user.args[1] is node and not user.kwargs
                         and isinstance(user.args[0], torch.fx.Node)
                         and all(isinstance(value, torch.Tensor) and value.is_contiguous()
                                 and value.shape == expected.shape and value.dtype == expected.dtype
                                 for value in (user.args[0].meta.get('val'), user.meta.get('val')))
                         for user in users):
            with graph.inserting_after(node):
                packed = graph.call_function(aten.clone.default, (node,),
                                             {'memory_format': torch.contiguous_format})
                packed.meta = {key: val for key, val in node.meta.items() if key != 'tensor_meta'}
                packed.meta['val'] = expected.clone(memory_format=torch.contiguous_format)
            for user in users:
                user.replace_input_with(node, packed)
            change['packed_output'] = packed.name
        changes.append(change)
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes


def nearest_resize_request(node):
    """Return one dense source and layout operations for positive integer scales."""
    source, operations = _nearest_resize_geometry(node)
    before, after = source.meta['val'], node.meta['val']
    if max(before.numel(), after.numel()) * before.element_size() > _SLAB_BYTES:
        raise ValueError('nearest resize exceeds the 64 MiB dense layout value limit')
    operations = operations or [{'op': 'clone'}]
    program = build_layout(before.shape, str(before.dtype).removeprefix('torch.'), operations)
    if program.output_shape != tuple(after.shape):
        raise ValueError('nearest resize output differs from the selected repeat operations')
    return source, operations


def lower_large_nearest_resize(exported):
    """Join bounded runs of adjacent channel planes in their original batch/channel order."""
    import torch
    from torch.fx.node import map_arg

    from .concat_rules import build_concat

    graph = exported.graph
    aten = torch.ops.aten
    changes = []
    for node in list(graph.nodes):
        if node.op != 'call_function' or str(node.target) not in TARGETS:
            continue
        try:
            source, operations = _nearest_resize_geometry(node)
        except ValueError:
            continue
        before, after = source.meta['val'], node.meta['val']
        output_bytes = after.numel() * after.element_size()
        if not _SLAB_BYTES < output_bytes <= _OUTPUT_BYTES:
            continue
        expected = tuple(after.shape)
        if tuple(after.stride()) != _strides(expected):
            continue
        plane_bytes = prod(expected[2:]) * after.element_size()
        planes_per_slab = _SLAB_BYTES // plane_bytes
        if not planes_per_slab:
            continue
        planes = expected[0] * expected[1]
        slab_sizes = [min(planes_per_slab, planes - start)
                      for start in range(0, planes, planes_per_slab)]
        dtype = str(after.dtype).removeprefix('torch.')
        # Batches and channels share one contiguous leading axis. Concatenating
        # there yields the original N,C order without a large permutation.
        operations = [dict(operation, dim=operation['dim'] - 1) for operation in operations]
        try:
            specs = []
            for size in slab_sizes:
                slab = build_layout((size, *before.shape[2:]), dtype, operations or [{'op': 'clone'}])
                specs.append({'shape': slab.output_shape, 'stride': _strides(slab.output_shape),
                              'dtype': dtype})
            joined = build_concat(specs, {'dim': 0})
            if joined.shape != (planes, *expected[2:]):
                continue
        except ValueError:
            continue

        def emit(op, *args):
            values = map_arg(args, lambda operand: operand.meta['val'])
            result = graph.call_function(op, args)
            result.meta = {key: value for key, value in node.meta.items()
                           if key not in ('val', 'tensor_meta')}
            result.meta['val'] = op(*values)
            return result

        with graph.inserting_before(node):
            flat = emit(aten.view.default, source, (planes, *before.shape[2:]))
            parts = []
            start = 0
            for size in slab_sizes:
                part = emit(aten.slice.Tensor, flat, 0, start, start + size)
                for operation in operations:
                    part = emit(aten.repeat_interleave.self_int, part,
                                operation['repeats'], operation['dim'])
                parts.append(part)
                start += size
            combined = emit(aten.cat.default, parts, 0)
            result = emit(aten.view.default, combined, expected)
        node.replace_all_uses_with(result)
        graph.erase_node(node)
        changes.append({'node': node.name, 'slab_channels': slab_sizes})

    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes
