"""Public TCL: in-bounds masked windows, explicit layout, FP32 contraction.

Admission lives in value_kernels.conv1d_geometry. Never zero-pad by multiplying
invalid lanes: NaN * 0 would change convolution semantics.
"""


def depthwise_conv1d_geometry(specs, attrs):
    """Bound the short causal depthwise family independently of model identity."""
    if len(specs) not in (2, 3) or any(s['dtype'] != 'bfloat16' for s in specs):
        raise ValueError('depthwise Conv1d requires BF16 input/weight/optional bias')
    if set(attrs) != {'stride', 'padding', 'dilation', 'groups'} or any(type(v) is not int for v in attrs.values()):
        raise ValueError('depthwise Conv1d needs static integer attributes')
    x, w = (s['shape'] for s in specs[:2])
    # shortcut: public gather lowering rejects C=1 or T=1; revisit after compiler support changes.
    if (len(x) != 3 or len(w) != 3 or any(type(n) is not int or n < 1 for n in (*x, *w))
            or min(x[1:]) < 2 or w[0] != x[1] or w[1] != 1 or w[2] not in (3, 4)
            or attrs != {'stride': 1, 'padding': w[2] - 1, 'dilation': 1, 'groups': x[1]}
            or (len(specs) == 3 and specs[2]['shape'] != [w[0]])):
        raise ValueError('qualified depthwise Conv1d is C=O=groups>=2/T>=2/K3-or-4/padK-1/stride1/dilation1')
    b, c, t = x
    k = w[2]
    u = t + k - 1
    if b * c * k * u * 2 > 128 << 20:
        raise ValueError('Conv1d packing exceeds 128MiB')
    return {'B': b, 'C': c, 'T': t, 'O': c, 'K': k, 'U': u, 'One': 1,
            'Step': 1, 'Padding': k - 1, 'Groups': c}, [b, c, u]


def _build_depthwise_conv1d(dims, *, bias):
    sizes = {k: dims[k] for k in ('B', 'C', 'T', 'K', 'U', 'One')}
    t, k, u, padding = (dims[a] for a in ('T', 'K', 'U', 'Padding'))
    parameters = ['    x: [B, C, T]/bf16', '    w: [C, One, K]/bf16']
    if bias:
        parameters.append('    bias: [C]/bf16')
    parameters.append('    U: Axis')
    source = 'def conv1d<' + ', '.join(f'{a}={n}' for a, n in sizes.items()) + '>(\n'
    source += ',\n'.join(parameters) + '\n) -> [B, C, U]/bf16:\n'
    source += ''.join(f'    assert {a} == {n}\n' for a, n in sizes.items())
    source += f'''    time_major: [B, T, C]/bf16 = tk.TensorOperation(
        %0 = read(x)
        write.to([B, T, C]/bf16)
    )
    zero: [One]/i32 = arange(One)
    sequence: [T]/i32 = arange(T)
    last: [One]/i32 = arange(start={t - 1}, {t})
    positions: [U]/i32 = arange(U)
'''
    for tap in range(k):
        left = padding - tap
        indices = ['zero'] * left + ['sequence'] + ['last'] * tap
        source += f'''    indices{tap}: [U]/i32 = concat([{', '.join(indices)}])
    gathered{tap}: [B, U, C]/bf16 = gather(time_major, indices{tap}, T)
    left_masked{tap}: [B, U, C]/bf16 = tk.Elementwise(
        %0 = read(gathered{tap})
        %1 = read(positions)
        %2 = ve.exec(if %1 < i{left} {{ f0.0 }} else {{ %0 }})
        write.to([B, U, C]/bf16)
    )
    masked{tap}: [B, U, C]/bf16 = tk.Elementwise(
        %0 = read(left_masked{tap})
        %1 = read(positions)
        %2 = ve.exec(if %1 < i{left + t} {{ %0 }} else {{ f0.0 }})
        write.to([B, U, C]/bf16)
    )
    tap{tap}: [B, U, C, One]/bf16 = reshape(masked{tap})
'''
    source += '    windows: [B, U, C, K]/bf16 = concat([' + ', '.join(f'tap{i}' for i in range(k)) + '])\n'
    source += '''    values: [C, B, U, K]/bf16 = tk.TensorOperation(
        %0 = read(windows)
        write.to([C, B, U, K]/bf16)
    )
    weights: [C, K, One]/bf16 = reshape(w)
    projected: [C, B, U, One]/bf16 = tk.EinsumByDpe(
        %0 = read(values)
        %1 = read(weights)
'''
    if bias:
        source += '        %2 = read(bias)\n        %3 = dpe.exec(%0,%1 -> [C,B,U,One])\n        %4 = ve.exec(%3 + %2)\n'
    else:
        source += '        %2 = dpe.exec(%0,%1 -> [C,B,U,One])\n'
    source += '''        write.to([C, B, U, One]/bf16)
    )
    squeezed: [C, B, U]/bf16 = reshape(projected)
    result: [B, C, U]/bf16 = tk.TensorOperation(
        %0 = read(squeezed)
        write.to([B, C, U]/bf16)
    )
    return result
'''
    return source


def build_conv1d(dims, *, bias):
    if 'Groups' in dims:
        return _build_depthwise_conv1d(dims, bias=bias)
    b,c,t,o,u,step=(dims[k] for k in ('B','C','T','O','U','Step'))
    sizes={k:dims[k] for k in ('B','C','T','O','K','U','One','Rest','F')}
    parameters=['    x: [B, C, T]/bf16','    w: [O, C, K]/bf16']
    if bias:parameters.append('    bias: [O]/bf16')
    parameters += [f'    {a}: Axis' for a in ('U','One','Rest','F')]
    source='def conv1d<'+', '.join(f'{a}={n}' for a,n in sizes.items())+'>(\n'+',\n'.join(parameters)+'\n) -> [B, O, U]/bf16:\n'
    source+=''.join(f'    assert {a} == {n}\n' for a,n in sizes.items())
    source+=f'''    time_major: [B, T, C]/bf16 = tk.TensorOperation(
        %0 = read(x)
        write.to([B, T, C]/bf16)
    )
    zero: [One]/i32 = arange(One)
    first: [Rest]/i32 = arange(start={step-1}, {u*step-1}, step={step})
    before: [U]/i32 = concat([zero, first])
    center: [U]/i32 = arange(start=0, {u*step}, step={step})
    suffix: [Rest]/i32 = arange(start=1, {(u-1)*step+1}, step={step})
    last: [One]/i32 = arange(start={t-1}, {t})
    after: [U]/i32 = concat([suffix, last])
    positions: [U]/i32 = arange(U)
    wanted: [U]/i32 = arange(start=1, {u*step+1}, step={step})
    left: [B, U, C]/bf16 = gather(time_major, before, T)
    a: [B, U, C]/bf16 = tk.Elementwise(
        %0 = read(left)
        %1 = read(positions)
        %2 = ve.exec(if %1 > i0 {{ %0 }} else {{ f0.0 }})
        write.to([B, U, C]/bf16)
    )
    b: [B, U, C]/bf16 = gather(time_major, center, T)
    right: [B, U, C]/bf16 = gather(time_major, after, T)
    c: [B, U, C]/bf16 = tk.Elementwise(
        %0 = read(right)
        %1 = read(wanted)
        %2 = ve.exec(if %1 < i{t} {{ %0 }} else {{ f0.0 }})
        write.to([B, U, C]/bf16)
    )
    a1: [B, U, C, One]/bf16 = reshape(a)
    b1: [B, U, C, One]/bf16 = reshape(b)
    c1: [B, U, C, One]/bf16 = reshape(c)
    windows: [B, U, C, K]/bf16 = concat([a1, b1, c1])
    values: [B, U, F]/bf16 = reshape(windows)
    weights: [O, F]/bf16 = reshape(w)
    projected: [B, U, O]/bf16 = tk.EinsumByDpe(
        %0 = read(values)
        %1 = read(weights)
'''
    if bias:
        source+='        %2 = read(bias)\n        %3 = dpe.exec(%0,%1 -> [B,U,O])\n        %4 = ve.exec(%3 + %2)\n'
    else:source+='        %2 = dpe.exec(%0,%1 -> [B,U,O])\n'
    source+='''        write.to([B, U, O]/bf16)
    )
    result: [B, O, U]/bf16 = tk.TensorOperation(
        %0 = read(projected)
        write.to([B, O, U]/bf16)
    )
    return result
'''
    return source
