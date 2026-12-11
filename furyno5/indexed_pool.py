"""Static pooling windows with the original value and spatial index."""

from itertools import product
from math import prod

from .floating_bits import _emitter
from .pooling_rules import PoolingProgram
from .tcl_layout import _shape, _strides
from .window_table import emit_window_table


TARGETS={f'aten.max_pool{rank}d_with_indices.default':rank for rank in (2,3)}


def request(node):
    from .proposal_selection import _arguments

    rank=TARGETS[str(node.target)]
    _,kernel,stride,padding,dilation,ceil=_arguments(node,('self','kernel_size','stride',
        'padding','dilation','ceil_mode'),{'stride':(),'padding':0,'dilation':1,'ceil_mode':False})

    def axes(value):
        if type(value) is int:return [value]*rank
        if isinstance(value,(tuple,list)) and len(value) in (1,rank):
            return list(value)*rank if len(value)==1 else list(value)
        raise ValueError('indexed pooling needs static spatial tuples')

    if type(ceil) is not bool:raise ValueError('indexed pooling requires a static rounding mode')
    kernel=axes(kernel)
    stride=kernel if isinstance(stride,(tuple,list)) and not stride else axes(stride)
    return {'kernel':kernel,'stride':stride,'padding':axes(padding),'dilation':axes(dilation),
            'ceil':ceil,'result':'value'}


def build(specs,attrs):
    if len(specs)!=1 or set(attrs)!={'kernel','stride','padding','dilation','ceil','result'}:
        raise ValueError('indexed pooling needs one tensor and static window attributes')
    spec=specs[0];shape=_shape(spec['shape']);dtype=spec['dtype'];which=attrs['result']
    rank=len(attrs['kernel'])
    if (rank not in (2,3) or len(shape) not in (rank+1,rank+2) or dtype not in ('float32','bfloat16')
            or tuple(spec['stride'])!=_strides(shape) or which not in ('value','index')
            or type(attrs['ceil']) is not bool):
        raise ValueError('indexed pooling needs bounded dense BF16/FP32 spatial data')
    k,s,p,d=(attrs[field] for field in ('kernel','stride','padding','dilation'))
    if (any(len(vec)!=rank for vec in (k,s,p,d)) or any(type(n) is not int for n in (*k,*s,*p,*d))
            or any(not 1<=n<=16 for n in (*k,*s,*d)) or any(not 0<=pad<=size//2 for pad,size in zip(p,k))):
        raise ValueError('indexed pooling window geometry out of range')
    spatial=shape[-rank:];positions=[]
    for n,w,step,pad,gap in zip(spatial,k,s,p,d):
        extent=(n+2*pad-gap*(w-1)-1+(step-1 if attrs['ceil'] else 0))//step+1
        if attrs['ceil'] and (extent-1)*step>=n+pad:extent-=1
        if extent<1:raise ValueError('indexed pooling has an empty output axis')
        positions.append(extent)
    rows,area,window,windows=prod(shape[:-rank]),prod(spatial),prod(k),prod(positions)
    if rows*windows*window>1<<18 or 16*rows*(area+windows*window)>64<<20:
        raise ValueError('indexed pooling window table exceeds its budget')
    offsets=[];spatial_strides=_strides(spatial)
    for output in product(*(range(n) for n in positions)):
        window_offsets=[]
        for at in product(*(range(n) for n in k)):
            coordinate=[o*step-pad+tap*gap for o,step,pad,tap,gap in zip(output,s,p,at,d)]
            index=sum(q*stride for q,stride in zip(coordinate,spatial_strides))
            window_offsets.append(index if all(0<=q<n for q,n in zip(coordinate,spatial)) else -1)
        if max(window_offsets)<0:raise ValueError('indexed pooling has an entirely padded window')
        offsets.extend(window_offsets)
    result_shape=(*shape[:-rank],*positions)
    item,word,mask,infinity,lanes=(('f32','i32',2147483647,2139095040,4) if dtype=='float32'
                               else ('bf16','i16',32767,32640,8))
    ins=[f'A{i}' for i in range(len(shape))];outs=[f'Y{i}' for i in range(len(result_shape))]
    sizes=dict(zip(ins,shape)) | dict(zip(outs,result_shape))
    sizes.update(B=rows,T=window,F=windows*window,R=rows*windows,N=rows*windows*window,
                 S=rows*area,P=lanes,K=1)
    if which=='value' and word=='i16':sizes['Two']=2
    source_type=f'[{", ".join(ins)}]/{item}'
    result_type=f'[{", ".join(outs)}]/{item if which=="value" else "i32"}'
    params=[f'x: {source_type}',*(f'{axis}: Axis' for axis in sizes if axis not in ins)]
    bindings=', '.join(f'{a}={n}' for a,n in sizes.items())
    lines=[f'def indexed_pool<{bindings}>({", ".join(params)}) -> {result_type}:']
    lines.extend(f'    assert {a} == {n}' for a,n in sizes.items())
    taps=emit_window_table(lines,offsets=offsets,rows=rows,row_width=area,element=item)
    body,cast,op=_emitter(['R','T'])
    bits=cast('bits',word,taps)
    mag=op('magnitude','i32',[bits],f'%0 &_i i{mask}')
    neg=op('negative','i32',[mag],'i0 -_fxp %0')
    order=op('order','i32',[bits,neg,mag],'if %0 < i0 { %1 } else { %2 }')
    key=op('nan_key','i32',[mag,order],f'if %0 > i{infinity} {{ i2147483647 }} else {{ %1 }}')
    op('key','i32',['spatial_index',key],'if %0 < i0 { i-2147483648 } else { %1 }')
    lines.extend(body)
    lines.extend(['    best: [R]/i32 = tk.ReduceByVe(\n        %0 = read(key)\n'
                  '        %1 = ve.exec(max_i t[T] %0)\n        write.to([R]/i32)\n    )',
                  f'    position: [T]/i32 = arange(start=0, {window})',
                  '    reversed: [T]/i32 = tk.Elementwise(\n        %0 = read(position)\n'
                  f'        %1 = ve.exec(i{window-1} -_fxp %0)\n        write.to([T]/i32)\n    )'])
    body,_,op=_emitter(['R','T'])
    # Max-pooling selects the first equal finite maximum and the last NaN.
    preferred=op('priority','i32',['key','position','reversed'],
                 'if %0 == i2147483647 { %1 } else { %2 }')
    diff=op('difference','i32',['key','best'],'%0 -_fxp_sat %1')
    op('matching','i32',[diff,preferred],'if %0 == i0 { %1 } else { i-1 }')
    lines.extend(body)
    lines.extend(['    chosen: [R]/i32 = tk.ReduceByVe(\n        %0 = read(matching)\n'
                  '        %1 = ve.exec(max_i t[T] %0)\n        write.to([R]/i32)\n    )',
                  '    earliest: [R]/i32 = tk.Elementwise(\n        %0 = read(chosen)\n'
                  f'        %1 = ve.exec(i{window-1} -_fxp %0)\n        write.to([R]/i32)\n    )',
                  '    tap: [R]/i32 = tk.Elementwise(\n        %0 = read(best)\n        %1 = read(chosen)\n'
                  '        %2 = read(earliest)\n        %3 = ve.exec(if %0 == i2147483647 { %1 } else { %2 })\n'
                  '        write.to([R]/i32)\n    )'])
    lines.extend(['    tap_grid: [R,T]/i32 = tk.TensorOperation(\n        %0 = read(tap, broadcast_to=[R,T])\n'
                  '        write.to([R,T]/i32)\n    )'])
    body,_,op=_emitter(['R','T'])
    comparison=op('tap_difference','i32',['tap_grid','position'],'%0 -_fxp %1')
    source='bits' if which=='value' else 'spatial_index'
    op('selected','i32',[comparison,source],'if %0 == i0 { %1 } else { i-2147483648 }')
    lines.extend(body)
    lines.extend(['    selected_word: [R]/i32 = tk.ReduceByVe(\n        %0 = read(selected)\n'
                  '        %1 = ve.exec(max_i t[T] %0)\n        write.to([R]/i32)\n    )'])
    result='selected_word'
    if which=='value':
        if word=='i16':
            # Extract the low word with the same raw ABI as BF16 value-only pooling.
            lines.extend(['    expanded: [R,K]/i32 = reshape(selected_word)',
                          '    paired: [R,Two]/bf16 = transmute(expanded)',
                          '    low: [R,K]/bf16 = slice(paired, Two, 0)',
                          '    packed: [R,K]/bf16 = tk.TensorOperation(\n        %0 = read(low)\n'
                          '        write.to([R,K]/bf16)\n    )',
                          '    value: [R]/bf16 = reshape(packed)'])
        else:
            lines.append('    value: [R]/f32 = transmute(selected_word)')
        result='value'
    lines.extend([f'    y: {result_type} = reshape({result})','    return y'])
    return PoolingProgram('\n'.join(lines)+'\n',result_shape,dtype if which=='value' else 'int32')


def compile_indexed_pool(specs,attrs,*,artifact_root):
    from .tcl_compiler import compile_source

    program=build(specs,attrs)
    contract={'inputs':[dict(specs[0],name='x',kind='user_input',user_index=0)],
              'outputs':[{'name':'y','shape':list(program.shape),'stride':list(_strides(program.shape)),
                          'dtype':program.dtype}],
              'source_identity':{'kind':'indexed-pooling','attributes':attrs},
              'tcl_rule':'ordered_indexed_pool_v1'}
    return compile_source(program.dsl,contract,artifact_root=artifact_root).contract
