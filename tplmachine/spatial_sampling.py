"""Bounded FP32 spatial sampling through public TCL gathers and vector arithmetic."""

import os
from dataclasses import dataclass

from .tcl_layout import _dense, _strides


TARGETS = {
    'aten.grid_sampler.default': 'grid',
    'aten.grid_sampler_2d.default': 'grid',
    'aten.upsample_bilinear2d.default': 'resize',
    'aten.upsample_bilinear2d.vec': 'resize',
    'aten.upsample_nearest2d.default': 'nearest',
    'aten.upsample_nearest2d.vec': 'nearest',
}


@dataclass(frozen=True)
class SpatialSamplingProgram:
    dsl: str
    shape: tuple[int, int, int, int]
    dtype: str = 'float32'


def spatial_sampling_request(node):
    """Read only the ATen overloads with explicit, static spatial semantics."""
    from torch.fx import Node

    target = str(node.target)
    operation = TARGETS.get(target)
    if operation == 'grid':
        names = ('input', 'grid', 'interpolation_mode', 'padding_mode', 'align_corners')
    elif target == 'aten.upsample_bilinear2d.vec':
        names = ('input', 'output_size', 'align_corners', 'scale_factors')
    elif operation == 'resize':
        names = ('self', 'output_size', 'align_corners', 'scales_h', 'scales_w')
    elif operation == 'nearest':
        if target.endswith('.vec'):
            names = ('input', 'output_size', 'scale_factors')
        else:
            names = ('self', 'output_size', 'scales_h', 'scales_w')
    else:
        raise ValueError('unsupported spatial sampling overload')
    args = dict(zip(names, node.args))
    if (len(node.args) > len(names) or set(node.kwargs) - set(names)
            or args.keys() & node.kwargs.keys()):
        raise ValueError('duplicate or unknown spatial sampling arguments')
    args.update(node.kwargs)
    operands = [args.pop(names[0], None)]
    if operation == 'grid':
        operands.append(args.pop('grid', None))
        if (type(args.get('interpolation_mode')) is not int or args.pop('interpolation_mode') != 0
                or type(args.get('padding_mode')) is not int or args.pop('padding_mode') != 0):
            raise ValueError('grid sampling requires bilinear interpolation and zero padding')
    else:
        scales = args.get('scale_factors')
        if scales is not None and args.get('output_size') is None and isinstance(operands[0], Node):
            # Exact scales (out == in * s) map coordinates exactly like output_size.
            source, result = operands[0].meta.get('val'), node.meta.get('val')
            if (isinstance(scales, (list, tuple)) and len(scales) == 2 and source is not None and result is not None
                    and all(type(s) in (int, float) and size_in * s == size_out
                            for s, size_in, size_out in zip(scales, source.shape[-2:], result.shape[-2:]))):
                args['output_size'] = list(result.shape[-2:])
                args.pop('scale_factors')
        if any(args.pop(name, None) is not None for name in ('scale_factors', 'scales_h', 'scales_w')):
            raise ValueError('resize requires output_size with inferred scales')
        size = args.get('output_size')
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            raise ValueError('resize requires an explicit static output_size')
        args['output_size'] = list(size)
    if not all(isinstance(operand, Node) for operand in operands):
        raise ValueError('spatial sampling needs tensor operands')
    if operation != 'nearest' and type(args.get('align_corners')) is not bool:
        raise ValueError('spatial sampling needs a static align_corners')
    return operands, {'operation': operation, **args}


def _geometry(specs, attrs):
    if not isinstance(attrs, dict):
        raise ValueError('spatial sampling requires static attributes')
    operation = attrs.get('operation')
    keys = {'grid': {'operation', 'align_corners'}, 'resize': {'operation', 'align_corners', 'output_size'},
            'nearest': {'operation', 'output_size'}}
    if (operation not in keys or set(attrs) != keys[operation]
            or operation != 'nearest' and type(attrs['align_corners']) is not bool
            or len(specs) != (2 if operation == 'grid' else 1)):
        raise ValueError('unsupported spatial sampling contract')

    shapes = []
    for spec in specs:
        shape = tuple(spec['shape'])
        stride = tuple(spec['stride'])
        if (spec['dtype'] != 'float32' or len(shape) != 4 or len(stride) != 4
                or any(type(size) is not int or size < 1 for size in shape)
                or any(type(value) is not int or value < 0 for value in stride)
                or not _dense(shape, stride)):
            raise ValueError('spatial sampling needs dense static FP32 inputs')
        shapes.append(shape)
    batch, channels, height, width = shapes[0]
    if operation == 'grid':
        grid_batch, output_height, output_width, coordinate = shapes[1]
        if grid_batch != batch or coordinate != 2:
            raise ValueError('grid requires [B, OH, OW, 2] with matching batch')
    else:
        size = attrs['output_size']
        if (not isinstance(size, (tuple, list)) or len(size) != 2
                or any(type(value) is not int or value < 1 for value in size)):
            raise ValueError('resize needs two positive static output dimensions')
        output_height, output_width = size
        if operation == 'nearest' and any(
                source != dest and dest != 2 * source and source % dest != 0
                for source, dest in ((height, output_height), (width, output_width))):
            raise ValueError('nearest resize requires identity, exact integer downsampling or 2x upsampling per axis')
    pixels = batch * height * width
    samples = batch * output_height * output_width
    channel_slabs, metadata_slabs = (2, 8) if operation == 'nearest' else (12, 32)
    lanes = 4 if channels == 1 else channels
    if (max(height, width) > 32768 or max(output_height, output_width) > 1 << 24
            or 4 * (3 * pixels * lanes + (channel_slabs * lanes + metadata_slabs) * samples) > 128 << 20):
        raise ValueError('spatial sampling exceeds int32 indices or 128 MiB working set')
    return batch, channels, height, width, output_height, output_width


def _float(number):
    return 'f' + repr(float(number))


def build_spatial_sampling(specs, attrs):
    b, c, h, w, u, v = _geometry(specs, attrs)
    is_grid = attrs['operation'] == 'grid'
    is_nearest = attrs['operation'] == 'nearest'
    align = attrs.get('align_corners', False)
    sizes = {'B': b, 'C': c, 'H': h, 'W': w, 'U': u, 'V': v,
             'S': b * h * w, 'R': b * u * v}
    # The SDK gather requires a physical inner row axis. A sole channel can
    # be broadcast into a row, then projected back without changing its bits.
    lane = 'C' if c != 1 else 'Lane'
    if c == 1:
        sizes[lane] = 4
    if is_grid:
        sizes.update(XY=2, Z=1, Table=sizes['S'] + 1)
    lines = []

    def let(name, axes, dtype, expression):
        lines.append(f'    {name}: [{axes}]/{dtype} = {expression}')
        return name

    def vector(name, axes, dtype, arguments, expressions):
        output = f'[{axes}]/{dtype}'
        reads = [f'        %{i} = read({arg})' for i, arg in enumerate(arguments)]
        operations = [f'        %{i} = ve.exec({expr})'
                      for i, expr in enumerate(expressions, len(arguments))]
        body = '\n'.join((*reads, *operations, f'        write.to({output})'))
        return let(name, axes, dtype, f'tk.Elementwise(\n{body}\n    )')

    def reorder(name, axes, dtype, arg, *, expand=False):
        output = f'[{axes}]/{dtype}'
        broadcast = f', broadcast_to=[{axes}]' if expand else ''
        return let(name, axes, dtype, f'tk.TensorOperation(\n        %0 = read({arg}{broadcast})\n        write.to({output})\n    )')

    def positions(name, axis, extent, step=1):
        if extent == 1:
            return let(name, axis, 'i32', 'full(0)')
        return let(name, axis, 'i32', f'arange(start=0, {extent * step}, step={step})')

    def floor_index(name, geometry, coord):
        # to_i31 rounds. Comparing its converted value corrects either rounding
        # direction without affecting representable integral coordinates.
        approx = vector(f'near_{name}', geometry, 'i32', [coord], ['%0 to_i31'])
        near_float = vector(f'near_float_{name}', geometry, 'f32', [approx], ['%0 to_f31'])
        overshoot = vector(f'overshoot_{name}', geometry, 'f32', [coord, near_float], ['%1 - %0'])
        preceding = vector(f'preceding_{name}', geometry, 'i32', [approx], ['%0 -_fxp i1'])
        return vector(f'floor_{name}', geometry, 'i32', [approx, overshoot, preceding],
                      ['if %1 > f0.0 { %2 } else { %0 }'])

    def edge_index(name, geometry, index, input_size):
        edge = input_size - 1
        return vector(name, geometry, 'i32', [index], [f'if %0 > i{edge} {{ i{edge} }} else {{ %0 }}'])

    def nearest_index(name, axis, input_size, output_size):
        index = positions(f'output_{name}', axis, output_size)
        if output_size == 2 * input_size:
            index = vector(f'lower_{name}', axis, 'i32', [index], ['%0 >>> i1'])
        elif input_size > output_size and input_size % output_size == 0:
            index = positions(f'lower_{name}', axis, output_size, input_size // output_size)
        return reorder(f'index_{name}', 'B, U, V', 'i32', index, expand=True)

    def coordinates(name, axis, grid_index, input_size, output_size):
        geometry = 'B, U, V'
        if is_grid:
            raw = let(f'grid_{name}', geometry, 'f32', f'slice(grid, XY, {grid_index})')
            scale = (input_size - 1 if align else input_size) / 2
            expressions = ['%0 + f1.0', f'%1 * {_float(scale)}']
            if not align:
                expressions += ['%2 - f0.5']
            units = vector(f'units_{name}', geometry, 'f32', [raw], expressions)
            units_bits = let(f'units_bits_{name}', geometry, 'i32', f'transmute({units})')
            bits = vector(f'bits_{name}', geometry, 'i32', [units_bits],
                          ['%0 &_i i2139095040'])
            nonfinite = vector(f'nonfinite_{name}', geometry, 'i32', [bits],
                               ['if %0 == i2139095040 { i1 } else { i0 }'])
            # Clamp *before* conversion: even very large coordinates cannot
            # generate an invalid index. At -2 or input_size, no tap is valid.
            finite = vector(f'finite_{name}', geometry, 'f32', [units, nonfinite],
                            ['if %1 != i0 { f-2.0 } else { %0 }'])
            bounded = vector(f'bounded_{name}', geometry, 'f32', [finite],
                             ['%0 max_f f-2.0'])
            coord = vector(name, geometry, 'f32', [bounded],
                           [f'if %0 > {_float(input_size)} {{ {_float(input_size)} }} else {{ %0 }}'])
        else:
            axis_size = positions(f'output_{name}', axis, output_size)
            if input_size == output_size:
                # ATen duplicates the same tap, including at zero weight.
                index = reorder(f'index_{name}', geometry, 'i32', axis_size, expand=True)
                inverse = let(f'inverse_{name}', geometry, 'f32', 'full(1.0)')
                delta = let(f'delta_{name}', geometry, 'f32', 'full(0.0)')
                return index, index, inverse, delta
            scale = ((input_size - 1) / (output_size - 1) if output_size > 1 else 0) if align else input_size / output_size
            step = ['%0 to_f31']
            step += [f'%1 * {_float(scale)}'] if align else ['%1 + f0.5', f'%2 * {_float(scale)}', '%3 - f0.5']
            step += [f'%{len(step)} max_f f0.0']
            units = vector(f'units_{name}', axis, 'f32', [axis_size], step)
            coord = reorder(name, geometry, 'f32', units, expand=True)

        lower = floor_index(name, geometry, coord)
        if not is_grid:
            lower = edge_index(f'lower_{name}', geometry, lower, input_size)
        upper = vector(f'upper_{name}', geometry, 'i32', [lower],
                       ['%0 +_fxp i1'] if is_grid else
                       [f'if %0 < i{input_size - 1} {{ %0 +_fxp i1 }} else {{ %0 }}'])
        lower_float = vector(f'lower_float_{name}', geometry, 'f32', [lower], ['%0 to_f31'])
        distance = vector(f'distance_{name}', geometry, 'f32', [coord, lower_float], ['%0 - %1'])
        delta = distance
        if not is_grid:
            # At the last pixel ATen clips the index independently of its weight.
            positive = vector(f'positive_{name}', geometry, 'f32', [distance], ['%0 max_f f0.0'])
            delta = vector(f'delta_{name}', geometry, 'f32', [positive],
                           ['if %0 > f1.0 { f1.0 } else { %0 }'])
        inverse = vector(f'inverse_{name}', geometry, 'f32', [delta], ['f1.0 - %0'])
        return lower, upper, inverse, delta

    if is_nearest:
        taps_by_site = [('nearest', nearest_index('x', 'V', w, v), nearest_index('y', 'U', h, u))]
    else:
        ix0, ix1, left, right = coordinates('x', 'V', 0, w, v)
        iy0, iy1, top, bottom = coordinates('y', 'U', 1, h, u)
        taps_by_site = [('nw', ix0, iy0), ('ne', ix1, iy0), ('sw', ix0, iy1), ('se', ix1, iy1)]

    # Move channels into complete gather rows. Offsets encode the batch exactly
    # once; no dynamic address depends on a channel or on the compiler's tiling.
    reorder('pixels_nhwc', 'B, H, W, C', 'f32', 'image')
    planar = 'pixels_nhwc'
    if c == 1:
        squeezed = let('pixels_single', 'B, H, W', 'f32', 'reshape(pixels_nhwc)')
        planar = reorder('pixels_wide', f'B, H, W, {lane}', 'f32', squeezed, expand=True)
    let('pixels', f'S, {lane}', 'f32', f'reshape({planar})')
    if is_grid:
        let('zero', f'Z, {lane}', 'f32', 'full(0.0)')
        table = let('pixels_with_zero', f'Table, {lane}', 'f32', 'concat([pixels, zero])')
        table_axis = 'Table'
    else:
        table, table_axis = 'pixels', 'S'

    offsets = positions('batch_offsets', 'B', b, h * w)
    # The working-set bound guarantees |y * W| < 2**24, so the product and
    # integer conversion are exact even though the VE multiply is FP32.
    rows = {iy: vector(f'row_{iy}', 'B, U, V', 'i32', [iy],
                   ['%0 to_f31', f'%1 * {_float(w)}', '%2 to_i31'])
            for iy in dict.fromkeys(iy for _, _, iy in taps_by_site)}
    taps = []
    for site, ix, iy in taps_by_site:
        index = vector(f'lookup_{site}', 'B, U, V', 'i32', [rows[iy], ix, offsets],
                       ['%0 +_fxp %1', '%3 +_fxp %2'])
        if is_grid:
            sentinel = sizes['S']
            for label, source, condition in (('left', ix, '< i0'), ('right', ix, f'> i{w - 1}'),
                                             ('top', iy, '< i0'), ('bottom', iy, f'> i{h - 1}')):
                index = vector(f'{site}_{label}_checked', 'B, U, V', 'i32', [index, source],
                               [f'if %1 {condition} {{ i{sentinel} }} else {{ %0 }}'])
        flat = let(f'flat_{site}', 'R', 'i32', f'reshape({index})')
        gathered = let(f'gathered_{site}', f'R, {lane}', 'f32', f'gather({table}, {flat}, {table_axis})')
        if c == 1:
            gathered = let(f'first_{site}', 'R', 'f32', f'slice({gathered}, {lane}, 0)')
        taps.append(let(f'tap_{site}', 'B, U, V, C', 'f32', f'reshape({gathered})'))

    if is_grid:
        weighted = []
        for site, tap, horizontal, vertical in zip(('nw', 'ne', 'sw', 'se'), taps,
                                                     (left, right, left, right), (top, top, bottom, bottom)):
            weight = vector(f'weight_{site}', 'B, U, V', 'f32', [horizontal, vertical], ['%0 * %1'])
            weighted.append(vector(f'weighted_{site}', 'B, U, V, C', 'f32', [tap, weight], ['%0 * %1']))
        result = vector('sampled', 'B, U, V, C', 'f32', weighted,
                        ['%0 + %1', '%4 + %2', '%5 + %3'])
        bad = vector('nonfinite', 'B, U, V', 'i32', ['nonfinite_x', 'nonfinite_y'], ['%0 |_i %1'])
        # Match the scalar CPU grid path's NaN result and never gather at NaN/Inf.
        bits = let('sampled_bits', 'B, U, V, C', 'i32', f'transmute({result})')
        selected = vector('sampled_selected', 'B, U, V, C', 'i32', [bits, bad],
                          ['if %1 != i0 { i2143289344 } else { %0 }'])
        result = let('sampled_safe', 'B, U, V, C', 'f32', f'transmute({selected})')
    elif is_nearest:
        result = taps[0]
    else:
        def blend(name, first, second, first_weight, second_weight):
            a = vector(f'{name}_first', 'B, U, V, C', 'f32', [first, first_weight], ['%0 * %1'])
            z = vector(f'{name}_second', 'B, U, V, C', 'f32', [second, second_weight], ['%0 * %1'])
            return vector(name, 'B, U, V, C', 'f32', [a, z], ['%0 + %1'])

        horizontal = []
        for name, a, z in (('north', taps[0], taps[1]), ('south', taps[2], taps[3])):
            horizontal.append(blend(name, a, z, left, right))
        result = blend('sampled', *horizontal, top, bottom)
    reorder('output', 'B, C, U, V', 'f32', result)

    bindings = ', '.join(f'{axis}={size}' for axis, size in sizes.items())
    inputs = 'image: [B, C, H, W]/f32'
    if is_grid:
        inputs += ', grid: [B, U, V, XY]/f32'
    axes = ['S', 'R'] + (['Z', 'Table'] if is_grid else ['U', 'V'])
    if c == 1:
        axes.append(lane)
    axis_args = ', '.join(f'{axis}: Axis' for axis in axes)
    guards = ''.join(f'    assert {axis} == {size}\n' for axis, size in sizes.items())
    source = f'def spatial_sampling<{bindings}>({inputs}, {axis_args}) -> [B, C, U, V]/f32:\n'
    source += guards + '\n'.join(lines) + '\n    return output\n'
    return SpatialSamplingProgram(source, (b, c, u, v))


def compile_spatial_sampling(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    program = build_spatial_sampling(specs, attrs)
    names = ('image', 'grid')
    base = {
        'inputs': [dict(spec, name=names[i], kind='user_input', user_index=i) for i, spec in enumerate(specs)],
        'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                     'stride': list(_strides(program.shape))}],
        'source_identity': {'kind': 'public-fp32-spatial-sampling', 'attributes': attrs},
        'tcl_rule': ('fp32_spatial_nearest_gather_v1' if attrs['operation'] == 'nearest'
                     else 'fp32_spatial_bilinear_gather_v1'),
    }
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract


def _bf16_separable_resize(graph, node, source, attrs):
    """Bilinear resize of BF16 images as two DPE matmuls: width taps, then height taps.

    The tap matrices are the FP32 resize of an identity (the same kernel and
    coordinates as the FP32 route); they depend on no input, so the runtime
    computes them once at load. Per request: [C*H, W] @ [W, V], then
    [C, U, H] @ [C, H, V], with FP32 accumulation and BF16 operands.
    """
    import torch
    from torch.fx.node import map_arg
    from .batched_matmul import build_batched_matmul
    aten = torch.ops.aten
    batch, channels, height, width = source.meta['val'].shape
    out_h, out_w = attrs['output_size']
    corners = attrs['align_corners']
    if batch != 1:
        return None

    def spec(shape):
        return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'bfloat16'}

    def fits(c):
        try:
            build_batched_matmul([spec((1, 1, c * height, width)), spec((1, 1, width, out_w))])
            build_batched_matmul([spec((1, c, out_h, height)), spec((1, c, height, out_w))])
            return True
        except ValueError:
            return False
    chunk = max((c for c in range(1, channels + 1) if fits(c)), default=0)
    if not chunk:
        return None
    inserted = []

    def emit(op, *args, **kwargs):
        val = op(*map_arg(args, lambda n: n.meta['val']), **kwargs)
        new = graph.call_function(op, args, kwargs)
        new.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
        new.meta['val'] = val
        inserted.append(new)
        return new

    def iota(n, axis, shape):
        """FP32 0..n-1 along ``axis`` of a static 4-D ``shape`` (a prepared axis iota)."""
        view = [1, 1, 1, 1]
        view[axis] = n
        value = emit(aten.view.default, emit(aten.arange.default, n, dtype=torch.float32), view)
        if list(shape) != view:
            value = emit(aten.clone.default, emit(aten.expand.default, value, list(shape)),
                         memory_format=torch.contiguous_format)
        return value

    def taps(size_in, size_out, inputs, outputs, copies=1):
        """Bilinear tap weights relu(1 - |src(o) - i|) as FP32, i along ``inputs``, o along ``outputs``.

        src follows PyTorch's linear source index: o * (in-1)/(out-1) with
        align_corners, else max(0, (o + 0.5) * in/out - 0.5); clamping to in-1
        puts the whole weight on the last pixel, like PyTorch's edge rule.
        """
        shape = [1, 1, 1, 1]
        shape[outputs] = size_out
        source_index = iota(size_out, outputs, shape)
        if corners:
            scale = (size_in - 1) / (size_out - 1) if size_out > 1 else 0.
            source_index = emit(aten.mul.Tensor, source_index, scale)
        else:
            source_index = emit(aten.sub.Tensor, emit(aten.mul.Tensor, emit(aten.add.Tensor, source_index, .5),
                                                      size_in / size_out), .5)
            source_index = emit(aten.relu.default, source_index)
        # min(s, in-1) = (in-1) - relu((in-1) - s), from operations the vector engine already runs
        last = float(size_in - 1)
        overshoot = emit(aten.relu.default, emit(aten.add.Tensor, emit(aten.mul.Tensor, source_index, -1.), last))
        source_index = emit(aten.add.Tensor, emit(aten.mul.Tensor, overshoot, -1.), last)
        grid = [1, 1, 1, 1]
        grid[inputs] = size_in
        grid[1] = copies  # repeated per channel by broadcasting, not by a copy
        pixels = iota(size_in, inputs, grid)
        distance = emit(aten.abs.default, emit(aten.sub.Tensor, pixels, source_index))
        return emit(aten.relu.default, emit(aten.add.Tensor, emit(aten.mul.Tensor, distance, -1.), 1.))

    across = emit(aten._to_copy.default, taps(width, out_w, 2, 3), dtype=torch.bfloat16)  # [1, 1, W, V]
    image = source if source.meta['val'].is_contiguous() else emit(
        aten.clone.default, source, memory_format=torch.contiguous_format)
    parts, down = [], {}
    for start in range(0, channels, chunk):
        size = min(chunk, channels - start)
        if size not in down:  # [1, size, U, H], one tap matrix per channel of the batched matmul
            down[size] = emit(aten._to_copy.default, taps(height, out_h, 3, 2, size), dtype=torch.bfloat16)
        part = image if size == channels else emit(
            aten.clone.default, emit(aten.slice.Tensor, image, 1, start, start + size), memory_format=torch.contiguous_format)
        wide = emit(aten.matmul.default, emit(aten.view.default, part, [1, 1, size * height, width]), across)
        parts.append(emit(aten.matmul.default, down[size], emit(aten.view.default, wide, [1, size, height, out_w])))
    out = parts[0] if len(parts) == 1 else emit(aten.cat.default, parts, 1)
    if out.meta['val'].shape != node.meta['val'].shape or out.meta['val'].dtype != node.meta['val'].dtype:
        for new in reversed(inserted):
            graph.erase_node(new)
        return None
    return out


def lower_large_spatial_resize(exported):
    """Split bilinear resizes over the working-set limit into channel slabs.

    Resizing is independent per channel, so slice -> resize -> concat along C is
    exact. BF16 inputs are widened to FP32 around the resize (the rule is FP32
    only); that is at least as accurate as eager BF16 interpolation.
    """
    import torch
    from torch.fx.node import map_arg

    graph, aten, changes = exported.graph, torch.ops.aten, []
    for node in list(graph.nodes):
        if node.op != 'call_function' or TARGETS.get(str(node.target)) != 'resize':
            continue
        try:
            (source,), attrs = spatial_sampling_request(node)
        except ValueError:
            continue
        value, result_value = source.meta.get('val'), node.meta.get('val')
        if (not isinstance(value, torch.Tensor) or value.dtype not in (torch.float32, torch.bfloat16)
                or value.ndim != 4 or any(type(n) is not int for n in value.shape)):
            continue
        batch, channels, height, width = value.shape

        def fits(c):
            try:
                _geometry([{'shape': [batch, c, height, width], 'stride': list(_strides((batch, c, height, width))),
                            'dtype': 'float32'}], attrs)
                return True
            except ValueError:
                return False
        widen = value.dtype == torch.bfloat16
        if fits(channels) and not widen:
            continue
        if widen and os.environ.get('FURYNO5_BF16_RESIZE', '1') != '0':
            with graph.inserting_before(node):
                out = _bf16_separable_resize(graph, node, source, attrs)
            if out is not None:
                node.replace_all_uses_with(out)
                graph.erase_node(node)
                changes.append({'node': node.name, 'channels': channels, 'bf16_matmul': True})
                continue
        slab = max((c for c in range(1, channels + 1) if fits(c)), default=0)
        if not slab:
            continue

        def emit(op, *args):
            result = graph.call_function(op, args)
            result.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            result.meta['val'] = op(*map_arg(args, lambda operand: operand.meta['val']))
            return result
        sizes = [min(slab, channels - start) for start in range(0, channels, slab)]
        with graph.inserting_before(node):
            wide = source
            if widen:
                wide = graph.call_function(aten._to_copy.default, (source,), {'dtype': torch.float32})
                wide.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
                wide.meta['val'] = value.to(torch.float32)
            parts, start = [], 0
            for size in sizes:
                part = emit(aten.slice.Tensor, wide, 1, start, start + size) if len(sizes) > 1 else wide
                parts.append(emit(aten.upsample_bilinear2d.default, part, attrs['output_size'], attrs['align_corners']))
                start += size
            out = emit(aten.cat.default, parts, 1) if len(parts) > 1 else parts[0]
            if widen:
                narrow = graph.call_function(aten._to_copy.default, (out,), {'dtype': torch.bfloat16})
                narrow.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
                narrow.meta['val'] = result_value
                out = narrow
        node.replace_all_uses_with(out)
        graph.erase_node(node)
        changes.append({'node': node.name, 'channels': channels, 'slab_channels': sizes, 'widened_bf16': widen})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes
