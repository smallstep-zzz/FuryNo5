"""Static dense BF16 convolution via device-side patch packing and contraction.

The DPE can suppress NaN products with a zero coefficient, as in BF16 Linear.
The tested numerical contract assumes finite operands.
"""

from math import prod

from .tcl_layout import _strides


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
    """Validate dense BF16 ordinary or multiplier-one depthwise convolution."""
    if len(specs) not in (2, 3) or any(s['dtype'] != 'bfloat16' for s in specs):
        raise ValueError('Conv2d requires BF16 input/weight/optional bias')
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
    working_bytes = 2 * (sum(map(prod, shapes)) + 2 * b * c * hp * wp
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


def _indexed_patches(dims, sizes):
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
    return lines


def build_conv2d(dims, *, bias):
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
