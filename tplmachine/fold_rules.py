"""Static column-to-image overlap accumulation on the NPU."""

from itertools import product
from math import prod

from .functional_updates import FunctionalUpdateProgram, _spec
from .tcl_layout import _strides
from .window_table import emit_window_table


def request(node):
    from .proposal_selection import _arguments

    fields=('self','output_size','kernel_size','dilation','padding','stride')
    base,*args=_arguments(node,fields)
    return base,dict(zip(fields[1:],args))


def build(specs,attrs):
    fields=('output_size','kernel_size','dilation','padding','stride')
    if len(specs)!=1 or set(attrs)!=set(fields):raise ValueError('fold requires static geometry')
    shape=_spec(specs[0]);dtype=specs[0]['dtype']
    if len(shape) not in (2,3):raise ValueError('fold requires an optionally batched column matrix')
    vals=[attrs[key] for key in fields]
    if any(not isinstance(pair,(tuple,list)) or len(pair)!=2 or any(type(n) is not int for n in pair)
           for pair in vals):raise ValueError('fold requires static spatial pairs')
    image,kernel,dilation,padding,stride=vals
    if any(n<=0 for n in (*image,*kernel,*dilation,*stride)) or min(padding)<0:
        raise ValueError('fold geometry out of range')
    grid=[(size+2*pad-gap*(tap-1)-1)//step+1
          for size,pad,gap,tap,step in zip(image,padding,dilation,kernel,stride)]
    taps=prod(kernel);columns=shape[-1];batch=shape[0] if len(shape)==3 else 1
    channels=shape[-2]//taps
    if min(grid)<=0 or channels*taps!=shape[-2] or prod(grid)!=columns:
        raise ValueError('fold source does not match calculated columns')
    rows=batch*channels;pixels=prod(image);updates=pixels*taps
    if 16*rows*(updates+taps*columns)>64<<20 or updates>1<<16:
        raise ValueError('fold window table exceeds its budget')
    result_shape=(*shape[:-2],channels,*image)
    column_strides=_strides(grid)
    offsets=[]
    for pixel in product(*(range(n) for n in image)):
        for tap_index,tap in enumerate(product(*(range(n) for n in kernel))):
            origins=[pos+pad-offset*gap for pos,pad,offset,gap in zip(pixel,padding,tap,dilation)]
            location=[orig//step for orig,step in zip(origins,stride)]
            valid=all(orig%step==0 and 0<=j<n for orig,step,j,n in zip(origins,stride,location,grid))
            offsets.append(tap_index*columns+sum(x*s for x,s in zip(location,column_strides)) if valid else -1)
    item,lanes=('f32',4) if dtype=='float32' else ('bf16',8)
    ins=[f'A{i}' for i in range(len(shape))];outs=[f'Y{i}' for i in range(len(result_shape))]
    sizes=dict(zip(ins,shape)) | dict(zip(outs,result_shape))
    sizes.update(B=rows,F=updates,R=rows*pixels,T=taps,N=rows*updates,S=prod(shape),P=lanes,K=1)
    input_type=f'[{", ".join(ins)}]/{item}';out_type=f'[{", ".join(outs)}]/{item}'
    params=[f'x: {input_type}',*(f'{axis}: Axis' for axis in sizes if axis not in ins)]
    bindings=', '.join(f'{a}={n}' for a,n in sizes.items())
    lines=[f'def fold_columns<{bindings}>({", ".join(params)}) -> {out_type}:']
    lines.extend(f'    assert {a} == {n}' for a,n in sizes.items())
    gather=emit_window_table(lines,offsets=offsets,rows=rows,row_width=taps*columns,element=item)
    lines.extend([f'    terms: [R,T]/f32 = tk.Elementwise(\n        %0 = read(spatial_index)\n'
                  f'        %1 = read({gather})\n        %2 = ve.exec(if %0 < i0 {{ f0.0 }} else {{ %1 }})\n'
                  '        write.to([R,T]/f32)\n    )',
                  f'    overlap: [R]/{item} = tk.ReduceByVe(\n        %0 = read(terms)\n'
                  f'        %1 = ve.exec(+ t[T] %0)\n        write.to([R]/{item})\n    )',
                  f'    y: {out_type} = reshape(overlap)','    return y'])
    return FunctionalUpdateProgram('\n'.join(lines)+'\n',result_shape,dtype,_strides(result_shape))


def compile_fold(specs,attrs,*,artifact_root):
    from .tcl_compiler import compile_source

    program=build(specs,attrs)
    contract={'inputs':[dict(specs[0],name='x',kind='user_input',user_index=0)],
              'outputs':[{'name':'y','shape':list(program.shape),'stride':list(program.output_stride),
                          'dtype':program.dtype}],
              'source_identity':{'kind':'static-column-to-image','attributes':attrs},
              'tcl_rule':'bounded_column_overlap_v1'}
    return compile_source(program.dsl,contract,artifact_root=artifact_root).contract
