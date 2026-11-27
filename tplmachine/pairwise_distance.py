"""Static condensed Euclidean distances using the public NPU gather and reduction."""

from .reduction_rules import ReductionProgram
from .tcl_layout import _shape, _strides


def build(specs,attrs):
    if len(specs)!=1 or set(attrs)!={'p'} or type(attrs['p']) not in (float,int) or attrs['p']!=2:
        raise ValueError('condensed distance requires p=2 and one input')
    spec=specs[0];shape=_shape(spec['shape'])
    if len(shape)!=2 or spec['dtype']!='float32' or tuple(spec['stride'])!=_strides(shape):
        raise ValueError('condensed distance needs a dense FP32 matrix')
    rows,width=shape
    pairs=rows*(rows-1)//2
    if not pairs or width%4 or pairs*width>1<<18:
        raise ValueError('condensed distance needs aligned rows and bounded pair data')
    left=', '.join(str(i) for i in range(rows) for _ in range(i+1,rows))
    right=', '.join(str(j) for i in range(rows) for j in range(i+1,rows))
    source=f'''def condensed_distance<R={rows}, D={width}, N={pairs}>(x: [R,D]/f32, N: Axis) -> [N]/f32:
    assert R == {rows}
    assert D == {width}
    assert N == {pairs}
    first: [N]/i32 = vector([{left}])
    second: [N]/i32 = vector([{right}])
    a: [N,D]/f32 = gather(x, first, R)
    b: [N,D]/f32 = gather(x, second, R)
    delta: [N,D]/f32 = tk.Elementwise(
        %0 = read(a)
        %1 = read(b)
        %2 = ve.exec(%0 - %1)
        write.to([N,D]/f32)
    )
    squares: [N,D]/f32 = tk.Elementwise(
        %0 = read(delta)
        %1 = ve.exec(%0 * %0)
        write.to([N,D]/f32)
    )
    y: [N]/f32 = tk.ReduceByVe(
        %0 = read(squares)
        %1 = ve.exec(+ t[D] %0)
        %2 = ve.exec(sqrt %1)
        write.to([N]/f32)
    )
    return y
'''
    return ReductionProgram(source,(pairs,),'float32')


def compile_condensed_distance(specs,attrs,*,artifact_root):
    from .tcl_compiler import compile_source

    program=build(specs,attrs)
    contract={'inputs':[dict(specs[0],name='x',kind='user_input',user_index=0)],
              'outputs':[{'name':'y','dtype':program.dtype,'shape':list(program.shape),'stride':[1]}],
              'source_identity':{'kind':'condensed-euclidean-distance'},
              'tcl_rule':'fp32_condensed_euclidean_v1'}
    return compile_source(program.dsl,contract,artifact_root=artifact_root).contract
