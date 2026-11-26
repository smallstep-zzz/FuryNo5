"""Device-side FP32 patch gathering with one zero sentinel row."""


def sentinel_patches(dims, sizes, dtype='f32'):
    """Emit ordinary batch-one patches, flattened in C/KH/KW filter order."""
    positive = ('B', 'C', 'H', 'W', 'KH', 'KW', 'U', 'V', 'P', 'R', 'F', 'G', 'SH', 'SW')
    groups = dims.get('Groups', 1)
    if (dtype != 'f32' or dims.get('B') != 1 or type(groups) is not int
            or not (groups == 1 or groups == dims.get('C') == dims.get('K'))
            or any(type(dims.get(k)) is not int or dims[k] < 1 for k in positive)
            or any(type(dims.get(k)) is not int or dims[k] < 0 for k in ('PH', 'PW'))):
        raise ValueError('Sentinel patches require batch-one ordinary/depthwise FP32 geometry')
    h, w, kh, kw, u, v, c, sh, sw, ph, pw = (
        dims[k] for k in ('H', 'W', 'KH', 'KW', 'U', 'V', 'C', 'SH', 'SW', 'PH', 'PW'))
    if (u != (h + 2*ph - kh)//sh + 1 or v != (w + 2*pw - kw)//sw + 1
            or dims['P'] != u*v or dims['R'] != kh*kw
            or dims['F'] != c*kh*kw or dims['G'] != u*v*kh*kw):
        raise ValueError('Sentinel patch geometry is inconsistent')
    t = h*w
    offset = ph*w + pw
    raw_max = ((u-1)*sh + kh-1)*w + (v-1)*sw + kw-1
    integer_limits = (t+1, offset, raw_max, u*sh*w, kh*w, v*sw, kw,
                      (ph+h)*w, pw+w, dims['P'], dims['R'], dims['F'], dims['G'])
    if max(integer_limits) > (1 << 31)-1:
        raise ValueError('Sentinel patch offsets exceed i32')
    sizes.update(T=t, Z=t+1, One=1)
    lines = [
        '    unpadded: [B, C, T]/f32 = reshape(x)',
        '    pixels: [B, T, C]/f32 = tk.TensorOperation(\n'
        '        %0 = read(unpadded)\n        write.to([B, T, C]/f32)\n    )',
        '    zero_row: [B, One, C]/f32 = full(0.0)',
        '    table: [B, Z, C]/f32 = concat([pixels, zero_row])',
    ]

    def coordinate(name, first, second, first_step, second_step):
        axes = f'[{first}, {second}]'
        lines.extend([
            f'    {name}_frames: [{first}]/i32 = arange(start=0, {dims[first]*first_step}, step={first_step})',
            f'    {name}_taps: [{second}]/i32 = arange(start=0, {dims[second]*second_step}, step={second_step})',
            f'    {name}_rows: {axes}/i32 = tk.TensorOperation(\n'
            f'        %0 = read({name}_frames, broadcast_to={axes})\n'
            f'        write.to({axes}/i32)\n    )',
            f'    {name}: {axes}/i32 = tk.Elementwise(\n'
            f'        %0 = read({name}_rows)\n        %1 = read({name}_taps)\n'
            f'        %2 = ve.exec(%0 +_fxp %1)\n        write.to({axes}/i32)\n    )',
        ])

    coordinate('row_offsets', 'U', 'KH', sh*w, w)
    coordinate('col_offsets', 'V', 'KW', sw, 1)
    grid = '[U, V, KH, KW]'
    for name in ('row_offsets', 'col_offsets'):
        lines.append(f'    {name}_grid: {grid}/i32 = tk.TensorOperation(\n'
                     f'        %0 = read({name}, broadcast_to={grid})\n'
                     f'        write.to({grid}/i32)\n    )')
    # Independent bounds prevent an invalid horizontal coordinate wrapping rows.
    packed_axes = '[C, B, P, R]' if groups > 1 else '[B, P, C, R]'
    lines.extend([
        f'    raw_indices: {grid}/i32 = tk.Elementwise(\n'
        '        %0 = read(row_offsets_grid)\n        %1 = read(col_offsets_grid)\n'
        '        %2 = ve.exec(%0 +_fxp %1)\n'
        f'        %3 = ve.exec(%2 -_fxp i{offset})\n'
        f'        write.to({grid}/i32)\n    )',
        f'    row_masked: {grid}/i32 = tk.Elementwise(\n'
        '        %0 = read(raw_indices)\n        %1 = read(row_offsets_grid)\n'
        f'        %2 = ve.exec(if %1 < i{ph*w} {{ i{t} }} else {{ %0 }})\n'
        f'        %3 = ve.exec(if %1 < i{(ph+h)*w} {{ %2 }} else {{ i{t} }})\n'
        f'        write.to({grid}/i32)\n    )',
        f'    grid: {grid}/i32 = tk.Elementwise(\n'
        '        %0 = read(row_masked)\n        %1 = read(col_offsets_grid)\n'
        f'        %2 = ve.exec(if %1 < i{pw} {{ i{t} }} else {{ %0 }})\n'
        f'        %3 = ve.exec(if %1 < i{pw+w} {{ %2 }} else {{ i{t} }})\n'
        f'        write.to({grid}/i32)\n    )',
        '    indices: [G]/i32 = reshape(grid)',
        '    gathered: [B, G, C]/f32 = gather(table, indices, Z)',
        '    patch_major: [B, P, R, C]/f32 = reshape(gathered)',
        f'    packed: {packed_axes}/f32 = tk.TensorOperation(\n'
        f'        %0 = read(patch_major)\n        write.to({packed_axes}/f32)\n    )',
    ])
    return lines
