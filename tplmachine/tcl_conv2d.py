"""Static dense convolution via device-side patch packing and contraction.

The DPE can suppress NaN products with a zero coefficient, as in BF16 Linear.
The tested numerical contract assumes finite operands.
"""

from math import prod

from .tcl_layout import _strides


# Bound one vector contraction independently of the complete image's size.
_FP32_TILE_SIDE = 8
_FP32_TILE_BYTES = 160 << 20
_FP32_MAX_TILES = 128


def _pair(value):
    if type(value) is int:
        return [value, value]
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(type(n) is int for n in value):
        return list(value)
    raise ValueError('Conv2d needs static integer pairs')


def conv2d_request(node):
    """Normalize the public ordinary convolution overloads without reading tensors."""
    import torch

    target = str(node.target)
    defaults = {'bias': None, 'stride': [1, 1], 'padding': [0, 0], 'dilation': [1, 1], 'groups': 1}
    if target == 'aten.conv2d.default' and 2 <= len(node.args) <= 7:
        x, w = node.args[:2]
        positional = dict(zip(defaults, node.args[2:]))
        if set(node.kwargs) - set(defaults) or set(node.kwargs) & set(positional):
            raise ValueError('unknown or duplicate Conv2d attributes')
        attrs = defaults | positional | dict(node.kwargs)
    elif target == 'aten.convolution.default' and len(node.args) == 9 and not node.kwargs:
        x, w, bias, stride, padding, dilation, transposed, output_padding, groups = node.args
        if transposed is not False or _pair(output_padding) != [0, 0]:
            raise ValueError('Conv2d requires ordinary convolution without output padding')
        attrs = dict(bias=bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
    else:
        raise ValueError('unqualified Conv2d overload or arity')
    bias = attrs.pop('bias')
    operands = [x, w] if bias is None else [x, w, bias]
    if any(not isinstance(v, torch.fx.Node) for v in operands):
        raise ValueError('Conv2d requires tensor operands')
    return operands, attrs | {key: _pair(attrs[key]) for key in ('stride', 'padding', 'dilation')}


def conv2d_geometry(specs, attrs):
    """Validate BF16 convolution or dense, complete FP32 patch projection."""
    if len(specs) not in (2, 3) or specs[0]['dtype'] not in ('bfloat16', 'float32') or any(
            s['dtype'] != specs[0]['dtype'] for s in specs):
        raise ValueError('Conv2d requires one BF16 or FP32 dtype for all operands')
    if set(attrs) != {'stride', 'padding', 'dilation', 'groups'} or type(attrs['groups']) is not int:
        raise ValueError('Conv2d requires static attributes and integer groups')
    groups = attrs['groups']
    sh, sw = _pair(attrs['stride'])
    ph, pw = _pair(attrs['padding'])
    if min(sh, sw, groups) < 1 or min(ph, pw) < 0 or _pair(attrs['dilation']) != [1, 1]:
        raise ValueError('Conv2d requires positive stride/groups, nonnegative padding and dilation=1')
    shapes = [s['shape'] for s in specs]
    if any(any(type(n) is not int or n < 1 for n in shape) or tuple(spec['stride']) != _strides(shape)
           for shape, spec in zip(shapes, specs)):
        raise ValueError('Conv2d inputs must be positive static dense tensors')
    x, w = shapes[:2]
    if (len(x) != 4 or len(w) != 4 or x[1] != groups * w[1]
            or len(specs) == 3 and list(shapes[2]) != [w[0]]):
        raise ValueError('Conv2d input, weight or bias geometry differs')
    b, c, h, width = x
    k, _, kh, kw = w
    depthwise = groups > 1
    if depthwise and (groups != c or groups != k):
        raise ValueError('grouped Conv2d requires one depthwise filter per input channel')
    hp, wp = h + 2 * ph, width + 2 * pw
    u, v = (hp - kh) // sh + 1, (wp - kw) // sw + 1
    if min(u, v) < 1:
        raise ValueError('Conv2d filter does not fit padded input')
    patch_count = u * v
    tap_count = kh * kw
    gathered = patch_count * tap_count
    output = [b, k, u, v]
    fp32 = specs[0]['dtype'] == 'float32'
    horizontal = fp32 and depthwise and b == h == kh == 1 and ph == 0
    if horizontal and (len(specs) != 2 or (sh, sw) != (1, 1) or kw < 3 or kw % 2 == 0
                       or pw != kw // 2):
        raise ValueError('FP32 horizontal depthwise Conv2d requires unit stride, odd width, symmetric padding and no bias')
    if fp32 and not horizontal:
        if (b != 1 or groups != 1 or ph or pw or (sh, sw) != (kh, kw)
                or (h, width) != (u * kh, v * kw)):
            raise ValueError('FP32 Conv2d requires batch-one complete nonoverlapping patches')
        if 4 * (sum(map(prod, shapes)) + 3 * prod(output)) > 128 << 20:
            raise ValueError('FP32 Conv2d layout and output exceed 128 MiB')
    else:
        working_bytes = (4 if fp32 else 2) * (sum(map(prod, shapes)) + 2 * b * c * hp * wp
                             + 2 * b * c * gathered + 2 * prod(output)) + 8 * gathered
        if working_bytes > 128 << 20:
            raise ValueError('Conv2d patch packing exceeds 128 MiB')
        # The gather is over one flattened padded spatial axis with dense channel rows.
        # shortcut: singleton gather rows/axes are not qualified by the current SDK.
        if min(c, hp * wp, gathered) < 2:
            raise ValueError('Conv2d patch gathering requires non-singleton spatial and channel rows')
    dims = {'B': b, 'C': c, 'H': h, 'W': width, 'K': k, 'KH': kh, 'KW': kw,
            'U': u, 'V': v, 'P': patch_count, 'R': tap_count, 'F': c * tap_count,
            'HP': hp, 'WP': wp, 'S': hp * wp, 'G': gathered,
            'SH': sh, 'SW': sw, 'PH': ph, 'PW': pw}
    if depthwise:
        dims.update(Groups=groups)
    return dims, output


def _fp32_tile_fits(dims, rows, columns, *, bias=False):
    patches, features, channels = rows * columns, dims['F'], dims['K']
    bias_values = (patches * channels + channels) if bias else 0
    return (max(rows, columns) <= _FP32_TILE_SIDE
            and 4 * (2 * patches * features + channels * features + patches * channels
                     + patches * channels * features + bias_values) <= _FP32_TILE_BYTES)


def fp32_patch_tiles(dims, *, bias=False):
    """Choose the fewest bounded spatial tiles, preserving the full reduction axis."""
    u, v = dims['U'], dims['V']
    candidates = [
        (rows, columns)
        for rows in range(1, min(u, _FP32_TILE_SIDE) + 1)
        for columns in range(1, min(v, _FP32_TILE_SIDE) + 1)
        if _fp32_tile_fits(dims, rows, columns, bias=bias)
    ]

    def count(tile):
        rows, columns = tile
        return ((u + rows - 1) // rows) * ((v + columns - 1) // columns)

    tile = min(candidates, key=lambda size: (count(size), -prod(size)), default=None)
    if tile is None or count(tile) > _FP32_MAX_TILES:
        raise ValueError('FP32 Conv2d exceeds the bounded vector tile budget')
    return tile


def fp32_patch_steps(dims, image, weight, output, *, bias=None):
    """Express large patches as ordinary device slices, reused Conv2d and concat."""
    rows, columns = fp32_patch_tiles(dims, bias=bias is not None)
    u, v = dims['U'], dims['V']
    if (rows, columns) == (u, v):
        return []
    b, c, k = dims['B'], dims['C'], dims['K']
    kh, kw = dims['KH'], dims['KW']
    steps = []

    def slice_axis(source, name, dim, start, end, shape):
        steps.append(('layout', {'operations': [{'op': 'slice', 'dim': dim,
                      'start': start, 'end': end}, {'op': 'contiguous'}]}, [source], name, shape))

    strips = []
    for top in range(0, u, rows):
        height = min(rows, u - top)
        strip = image
        if height != u:
            strip = f'{output}:input:{top}'
            slice_axis(image, strip, 2, top * kh, (top + height) * kh,
                       [b, c, height * kh, dims['W']])
        tiles = []
        for left in range(0, v, columns):
            width = min(columns, v - left)
            tile = strip
            if width != v:
                tile = f'{output}:input:{top}:{left}'
                slice_axis(strip, tile, 3, left * kw, (left + width) * kw,
                           [b, c, height * kh, width * kw])
            projected = f'{output}:patch:{top}:{left}'
            operands = [tile, weight] if bias is None else [tile, weight, bias]
            steps.append(('conv2d', {'stride': [kh, kw], 'padding': [0, 0],
                                    'dilation': [1, 1], 'groups': 1},
                          operands, projected, [b, k, height, width]))
            tiles.append(projected)
        joined = tiles[0]
        if len(tiles) > 1:
            joined = output if height == u else f'{output}:patch:{top}'
            steps.append(('concat', {'dim': 3}, tiles, joined, [b, k, height, v]))
        strips.append(joined)
    if len(strips) > 1:
        steps.append(('concat', {'dim': 2, 'pack_suffix': True}, strips, output, [b, k, u, v]))
    return steps


def _fp32_patch_source(dims, *, bias):
    if not _fp32_tile_fits(dims, dims['U'], dims['V'], bias=bias):
        raise ValueError('FP32 Conv2d needs bounded spatial tiles')
    sizes = {name: dims[name] for name in ('B', 'C', 'H', 'W', 'K', 'KH', 'KW', 'U', 'V', 'P', 'F')}
    axes = ', '.join(f'{name}={size}' for name, size in sizes.items())
    asserts = ''.join(f'    assert {name} == {size}\n' for name, size in sizes.items())
    bias_arg = '    bias: [K]/f32,\n' if bias else ''
    spatial = '[K]' if dims['P'] == 1 else '[K, P]'
    bias_add = f'''    shifted: {spatial}/f32 = tk.Elementwise(
        %0 = read(projected)
        %1 = read(bias)
        %2 = ve.exec(%0 + %1)
        write.to({spatial}/f32)
    )
''' if bias else ''
    result = 'shifted' if bias else 'projected'
    if dims['P'] == 1 and bias:
        return f'''def conv2d<{axes}>(
    x: [B, C, H, W]/f32,
    w: [K, C, KH, KW]/f32,
{bias_arg}    U: Axis, V: Axis, P: Axis, F: Axis
) -> [B, K, U, V]/f32:
{asserts}    values: [F]/f32 = reshape(x)
    weights: [K, F]/f32 = reshape(w)
    products: [K, F]/f32 = tk.Elementwise(
        %0 = read(weights)
        %1 = read(values)
        %2 = ve.exec(%0 * %1)
        write.to([K, F]/f32)
    )
    projected: [K]/f32 = tk.ReduceByVe(
        %0 = read(products)
        %1 = ve.exec(+ t[F] %0)
        write.to([K]/f32)
    )
{bias_add}    result: [B, K, U, V]/f32 = reshape({result})
    return result
'''
    return f'''def conv2d<{axes}>(
    x: [B, C, H, W]/f32,
    w: [K, C, KH, KW]/f32,
{bias_arg}    U: Axis, V: Axis, P: Axis, F: Axis
) -> [B, K, U, V]/f32:
{asserts}    split: [C, U, KH, V, KW]/f32 = reshape(x)
    packed: [U, V, C, KH, KW]/f32 = tk.TensorOperation(
        %0 = read(split)
        write.to([U, V, C, KH, KW]/f32)
    )
    values: [P, F]/f32 = reshape(packed)
    weights: [K, F]/f32 = reshape(w)
    projected: [K, P]/f32 = tk.EinsumByVe(
        %0 = read(values)
        %1 = read(weights)
        %2 = ve.exec(%0 * %1)
        %3 = ve.exec(+ t[F] %2)
        write.to([K, P]/f32)
    )
{bias_add}    result: [B, K, U, V]/f32 = reshape({result})
    return result
'''


def _indexed_patches(dims, sizes, dtype='bf16'):
    """Linear spatial indices are sums of output-frame and filter-tap offsets."""
    sh, sw, ph, pw, wp = (dims[key] for key in ('SH', 'SW', 'PH', 'PW', 'WP'))
    lines = []
    pixels = 'x'
    width_axis = 'W'
    if pw:
        sizes.update(WP=dims['WP'], PW=pw)
        lines += ['    left_right: [B, C, H, PW]/bf16 = full(0.0)',
                  '    padded_w: [B, C, H, WP]/bf16 = concat([left_right, x, left_right])']
        pixels, width_axis = 'padded_w', 'WP'
    if ph:
        sizes.update(HP=dims['HP'], PH=ph)
        lines += [f'    top_bottom: [B, C, PH, {width_axis}]/bf16 = full(0.0)',
                  f'    padded_h: [B, C, HP, {width_axis}]/bf16 = concat([top_bottom, {pixels}, top_bottom])']
        pixels = 'padded_h'
    lines += [f'    nchw: [B, C, S]/bf16 = reshape({pixels})',
              '    pixels: [B, S, C]/bf16 = tk.TensorOperation(\n'
              '        %0 = read(nchw)\n        write.to([B, S, C]/bf16)\n    )']

    def outer_sum(name, row, col, rows, columns):
        axes = f'[{row}, {col}]'
        lines.extend([
            f'    {name}_rows: {axes}/i32 = tk.TensorOperation(\n'
            f'        %0 = read({rows}, broadcast_to={axes})\n        write.to({axes}/i32)\n    )',
            f'    {name}: {axes}/i32 = tk.Elementwise(\n'
            f'        %0 = read({name}_rows)\n        %1 = read({columns})\n'
            f'        %2 = ve.exec(%0 +_fxp %1)\n        write.to({axes}/i32)\n    )',
        ])

    def offsets(name, row, col, flat, row_step, col_step):
        if dims[row] == dims[col] == 1:
            lines.append(f'    {name}: [{flat}]/i32 = full(0)')
        elif dims[row] == 1 or dims[col] == 1:
            step = col_step if dims[row] == 1 else row_step
            lines.append(f'    {name}: [{flat}]/i32 = arange(start=0, {dims[flat] * step}, step={step})')
        else:
            lines.extend([
                f'    {name}_row: [{row}]/i32 = arange(start=0, {dims[row] * row_step}, step={row_step})',
                f'    {name}_col: [{col}]/i32 = arange(start=0, {dims[col] * col_step}, step={col_step})',
            ])
            outer_sum(f'{name}_grid', row, col, f'{name}_row', f'{name}_col')
            lines.append(f'    {name}: [{flat}]/i32 = reshape({name}_grid)')

    offsets('frames', 'U', 'V', 'P', sh * wp, sw)
    if dims['R'] == 1:
        lines.append('    indices: [G]/i32 = reshape(frames)')
    else:
        offsets('taps', 'KH', 'KW', 'R', wp, 1)
        outer_sum('grid', 'P', 'R', 'frames', 'taps')
        lines.append('    indices: [G]/i32 = reshape(grid)')
    packed_axes = '[C, B, P, R]' if 'Groups' in dims else '[B, P, C, R]'
    lines += ['    gathered: [B, G, C]/bf16 = gather(pixels, indices, S)',
              '    patch_major: [B, P, R, C]/bf16 = reshape(gathered)',
              f'    packed: {packed_axes}/bf16 = tk.TensorOperation(\n'
              f'        %0 = read(patch_major)\n        write.to({packed_axes}/bf16)\n    )']
    return [line.replace('/bf16', '/'+dtype) for line in lines] if dtype != 'bf16' else lines


def _fp32_depthwise_source(dims):
    sizes = {name: dims[name] for name in ('B', 'C', 'H', 'W', 'KH', 'KW', 'U', 'V', 'P', 'R', 'S', 'G')}
    sizes['One'] = 1
    lines = _indexed_patches(dims, sizes, 'f32')
    parameters = ['x: [B, C, H, W]/f32', 'w: [C, One, KH, KW]/f32']
    parameters += [f'{name}: Axis' for name in sizes if name not in ('B', 'C', 'H', 'W', 'KH', 'KW', 'One')]
    axes = ', '.join(f'{name}={size}' for name, size in sizes.items())
    checks = ''.join(f'    assert {name} == {size}\n' for name, size in sizes.items())
    lines += ['    weights: [C, R]/f32 = reshape(w)',
              '    products: [C, B, P, R]/f32 = tk.Elementwise(',
              '        %0 = read(packed)', '        %1 = read(weights)',
              '        %2 = ve.exec(%0 * %1)', '        write.to([C, B, P, R]/f32)', '    )',
              '    projected: [C, B, P]/f32 = tk.ReduceByVe(',
              '        %0 = read(products)', '        %1 = ve.exec(+ t[R] %0)',
              '        write.to([C, B, P]/f32)', '    )']
    lines += ['    spatial: [C, B, U, V]/f32 = reshape(projected)',
              '    y: [B, C, U, V]/f32 = tk.TensorOperation(',
              '        %0 = read(spatial)', '        write.to([B, C, U, V]/f32)', '    )',
              '    return y']
    return (f'def conv2d<{axes}>(' + ', '.join(parameters) + ') -> [B, C, U, V]/f32:\n'
            + checks + '\n'.join(lines) + '\n')


def build_conv2d(dims, *, bias, dtype='bfloat16'):
    if dtype == 'float32':
        if 'Groups' in dims:
            if bias:
                raise ValueError('FP32 horizontal depthwise bias is outside the qualified route')
            return _fp32_depthwise_source(dims)
        return _fp32_patch_source(dims, bias=bias)
    depthwise = 'Groups' in dims
    sizes = {name: dims[name] for name in ('B', 'C', 'H', 'W', 'K', 'KH', 'KW', 'U', 'V', 'P', 'F')}
    parameters = ['    x: [B, C, H, W]/bf16', '    w: [K, C, KH, KW]/bf16']
    if bias:
        parameters.append('    bias: [K]/bf16')
    input_axes = {'B', 'C', 'H', 'W', 'K', 'KH', 'KW'}
    result_axes = '[B, K, U, V]'
    if depthwise:
        sizes.pop('K')
        sizes.pop('F')
        sizes['One'] = 1
        input_axes.add('One')
        parameters[1] = '    w: [C, One, KH, KW]/bf16'
        if bias:
            parameters[2] = '    bias: [C]/bf16'
        result_axes = '[B, C, U, V]'
    if (not depthwise and dims['PH'] == dims['PW'] == 0
            and dims['SH'] == dims['KH'] and dims['SW'] == dims['KW']
            and dims['H'] == dims['U'] * dims['KH'] and dims['W'] == dims['V'] * dims['KW']):
        # Nonoverlapping complete patches are just a reshape and a permutation.
        lines = ['    split: [B, C, U, KH, V, KW]/bf16 = reshape(x)',
                 '    packed: [B, U, V, C, KH, KW]/bf16 = tk.TensorOperation(\n'
                 '        %0 = read(split)\n        write.to([B, U, V, C, KH, KW]/bf16)\n    )']
    else:
        sizes.update({name: dims[name] for name in ('R', 'S', 'G')})
        lines = _indexed_patches(dims, sizes)
    parameters += [f'    {name}: Axis' for name in sizes if name not in input_axes]
    if depthwise:
        values = 'packed'
        weight_axes, project_axes, spatial_axes = '[C, R, One]', '[C, B, P, One]', '[C, B, U, V]'
    else:
        values = 'values'
        lines.append('    values: [B, P, F]/bf16 = reshape(packed)')
        weight_axes, project_axes, spatial_axes = '[K, F]', '[B, P, K]', '[B, U, V, K]'
    contraction = f'dpe.exec(%0,%1 -> {project_axes.replace(" ", "")})'
    lines += [f'    weights: {weight_axes}/bf16 = reshape(w)',
              f'    projected: {project_axes}/bf16 = tk.EinsumByDpe(',
              f'        %0 = read({values})', '        %1 = read(weights)']
    if bias:
        lines += ['        %2 = read(bias)', f'        %3 = {contraction}', '        %4 = ve.exec(%3 + %2)']
    else:
        lines.append(f'        %2 = {contraction}')
    lines += [f'        write.to({project_axes}/bf16)', '    )',
              f'    spatial: {spatial_axes}/bf16 = reshape(projected)',
              f'    result: {result_axes}/bf16 = tk.TensorOperation(\n'
              f'        %0 = read(spatial)\n        write.to({result_axes}/bf16)\n    )', '    return result']
    axes = ', '.join(f'{name}={size}' for name, size in sizes.items())
    asserts = ''.join(f'    assert {name} == {size}\n' for name, size in sizes.items())
    return (f'def conv2d<{axes}>(\n' + ',\n'.join(parameters) + f'\n) -> {result_axes}/bf16:\n'
            + asserts + '\n'.join(lines) + '\n')
