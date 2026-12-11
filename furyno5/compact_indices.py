"""Bounded stable compaction of a dense tensor into row-major coordinates."""

from math import prod

from .reduction_rules import ReductionProgram
from .tcl_layout import _shape, _strides


def build(specs,attrs):
    if len(specs)!=1 or attrs not in ({'mode':'count'},{'mode':'coordinates'}):
        raise ValueError('compact indices need one input and a static result form')
    spec=specs[0];shape=_shape(spec['shape']);size=prod(shape)
    input_types={'float32':'f32','bfloat16':'bf16','bool':'bool','int32':'i32'}
    dtype=spec['dtype'];element=input_types.get(dtype)
    rank=len(shape);mode=attrs['mode']
    if element is None or not 1<=rank<=5 or size>128 or tuple(spec['stride'])!=_strides(shape):
        raise ValueError('compact indices need a dense rank 1..5 input with at most 128 elements')
    axes=[f'A{i}' for i in range(rank)]
    dims=dict(zip(axes,shape)) | {'N':size}
    if mode=='coordinates':dims.update(S=size,D=rank,P=max(4,1<<(rank-1).bit_length()))
    geometry=f'[{", ".join(axes)}]/{element}'
    ret='[S,D]/i32' if mode=='coordinates' else '[]/i32'
    bind=', '.join(f'{a}={n}' for a,n in dims.items())
    params=', '.join([f'x: {geometry}',*(f'{a}: Axis' for a in dims if a not in axes)])
    lines=[f'def compact<{bind}>({params}) -> {ret}:']
    lines.extend(f'    assert {axis} == {n}' for axis,n in dims.items())
    lines.append(f'    flat: [N]/{element} = reshape(x)')

    def vector(name,tag,refs,expr):
        lines.append(f'    {name}: {tag} = tk.Elementwise(')
        lines.extend(f'        %{i} = read({ref})' for i,ref in enumerate(refs))
        lines.extend([f'        %{len(refs)} = ve.exec({expr})',f'        write.to({tag})','    )'])

    value='flat'
    if dtype!='int32':
        word={'float32':'i32','bfloat16':'i16','bool':'i8'}[dtype]
        lines.append(f'    bits: [N]/{word} = transmute(flat)')
        value='bits'
        if dtype!='bool':
            mask=2147483647 if dtype=='float32' else 32767
            vector('magnitude','[N]/i32',['bits'],f'%0 &_i i{mask}')
            value='magnitude'
    vector('present','[N]/i32',[value],'if %0 != i0 { i1 } else { i0 }')
    if mode=='count':
        vector('float_mask','[N]/f32',['present'],'%0 to_f31')
        lines.extend(['    y: []/i32 = tk.ReduceByVe(', '        %0 = read(float_mask)',
                      '        %1 = ve.exec(+ t[N] %0)','        %2 = ve.exec(%1 to_i31)',
                      '        write.to([]/i32)','    )','    return y'])
        return ReductionProgram('\n'.join(lines)+'\n',(),'int32')
    lines.extend(['    prefix: [N]/i32 = tk.ReduceByVe(', '        %0 = read(present)',
                  '        %1 = ve.exec(cumsum t[N] %0)','        write.to([N]/i32)','    )',
                  f'    sought: [S]/i32 = arange(start=1, {size+1})',
                  f'    addresses: [N]/i32 = arange(start=0, {size})',
                  '    sought_grid: [S,N]/i32 = tk.TensorOperation(',
                  '        %0 = read(sought, broadcast_to=[S,N])','        write.to([S,N]/i32)','    )'])
    vector('valid_ordinals','[N]/i32',['present','prefix'],'if %0 != i0 { %1 } else { i0 }')
    vector('difference','[S,N]/i32',['sought_grid','valid_ordinals'],'%0 -_fxp %1')
    vector('source_position','[S,N]/i32',['difference','addresses'],'if %0 == i0 { %1 } else { i-1 }')
    lines.extend(['    source_index: [S]/i32 = tk.ReduceByVe(', '        %0 = read(source_position)',
                  '        %1 = ve.exec(max_i t[N] %0)','        write.to([S]/i32)','    )'])
    vector('safe','[S]/i32',['source_index'],'if %0 < i0 { i0 } else { %0 }')
    strides=_strides(shape)
    rows=[[(i//stride)%dim for stride,dim in zip(strides,shape)]+[0]*(dims['P']-rank) for i in range(size)]
    coordinate_table=', '.join(str(v) for row in rows for v in row)
    lines.extend([f'    coordinate_table: [N,P]/i32 = vector([{coordinate_table}])',
                  '    gathered: [S,P]/i32 = gather(coordinate_table, safe, N)',
                  '    coords: [S,D]/i32 = slice(gathered, P, 0)',
                  '    y: [S,D]/i32 = tk.TensorOperation(',
                  '        %0 = read(coords)','        write.to([S,D]/i32)','    )','    return y'])
    return ReductionProgram('\n'.join(lines)+'\n',(size,rank),'int32')


def compile_compact_indices(specs,attrs,*,artifact_root):
    from .tcl_compiler import compile_source

    program=build(specs,attrs)
    contract={'inputs':[dict(specs[0],name='x',kind='user_input',user_index=0)],
              'outputs':[{'name':'y','shape':list(program.shape),'stride':list(_strides(program.shape)),
                          'dtype':program.dtype}],
              'source_identity':{'kind':'bounded-compact-indices','mode':attrs['mode']},
              'tcl_rule':'stable_compact_indices_v1'}
    return compile_source(program.dsl,contract,artifact_root=artifact_root).contract
