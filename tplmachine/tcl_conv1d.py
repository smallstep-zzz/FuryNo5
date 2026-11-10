"""Public TCL: in-bounds masked windows, explicit layout, FP32 contraction.

Admission lives in value_kernels.conv1d_geometry. Never zero-pad by multiplying
invalid lanes: NaN * 0 would change convolution semantics.
"""


def build_conv1d(dims, *, bias):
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
