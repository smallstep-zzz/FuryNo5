"""Bounded functional indexed updates with explicit checked destination indices."""

from math import prod

from .functional_updates import FunctionalUpdateProgram, _spec
from .proposal_selection import _arguments
from .tcl_layout import _dense, _dim, _shape, _strides, emit_flat_gather


TARGETS=frozenset(('aten.scatter.src','aten.scatter.value','aten.scatter_add.default',
                   'aten.scatter_reduce.two','aten.index_put.default','aten.masked_scatter.default'))


def request(node):
    from torch.fx import Node

    target=str(node.target)
    if target=='aten.masked_scatter.default':
        base,mask,source=_arguments(node,('self','mask','source'))
        if not all(isinstance(arg,Node) for arg in (base,mask,source)):
            raise ValueError('masked scatter requires three tensors')
        return [base,mask,source],{'mask':True}
    if target=='aten.index_put.default':
        base,indices,source,accumulate=_arguments(
            node,('self','indices','values','accumulate'),{'accumulate':False})
        if (not isinstance(indices,(list,tuple)) or len(indices)!=1 or type(accumulate) is not bool):
            raise ValueError('index_put needs one leading vector index and static accumulate')
        index,=indices
        attrs={'dim':0,'vector':True,'accumulate':accumulate,'include_self':True}
    elif target=='aten.scatter_reduce.two':
        base,dim,index,source,reduction,include_self=_arguments(node,
            ('self','dim','index','src','reduce','include_self'),{'include_self':True})
        if reduction!='sum' or type(include_self) is not bool:
            raise ValueError('scatter_reduce qualifies the sum reduction')
        attrs={'dim':dim,'vector':False,'accumulate':True,'include_self':include_self}
    else:
        fields=('self','dim','index','value' if target=='aten.scatter.value' else 'src')
        base,dim,index,source=_arguments(node,fields)
        attrs={'dim':dim,'vector':False,'accumulate':target=='aten.scatter_add.default','include_self':True}
    if not all(isinstance(arg,Node) for arg in (base,index)) or type(attrs['dim']) is not int:
        raise ValueError('indexed update needs tensors and a static axis')
    if target=='aten.scatter.value':
        if type(source) not in (float,int):raise ValueError('scatter.value needs a static numeric scalar')
        import torch

        meta=base.meta['val']
        with torch._subclasses.fake_tensor.unset_fake_temporarily():
            dtype=meta.dtype
            word={torch.float32:torch.int32,torch.bfloat16:torch.int16}.get(dtype)
            if word is None:raise ValueError('scatter.value supports FP32/BF16')
            attrs['fill_word']=torch.scalar_tensor(source,dtype=dtype,device='cpu').view(word).item()
        return [base,index],attrs
    if not isinstance(source,Node):raise ValueError('indexed update requires a source tensor')
    return [base,index,source],attrs


def build(specs,attrs):
    if attrs=={'mask':True}:
        return _masked_scatter(specs)
    keys={'dim','vector','accumulate','include_self'}
    fill=attrs.get('fill_word')
    if set(attrs)-{'fill_word'}!=keys or len(specs)!=(2 if fill is not None else 3):
        raise ValueError('unknown indexed update attributes')
    if any(type(attrs[k]) is not bool for k in keys-{'dim'}):
        raise ValueError('indexed update flags must be static bool')
    shape=_spec(specs[0]);dtype=specs[0]['dtype']
    dim=_dim(attrs['dim'],len(shape));vector=attrs['vector']
    indices=_shape(specs[1]['shape']);strides=tuple(specs[1]['stride'])
    if (specs[1]['dtype']!='int32' or len(strides)!=len(indices) or not _dense(indices,strides)
            or len(indices)!=(1 if vector else len(shape))):
        raise ValueError('indexed update needs a checked dense index tensor')
    selected=indices+shape[1:] if vector else indices
    if vector and dim!=0 or any(n>shape[i] for i,n in enumerate(selected) if i!=dim):
        raise ValueError('index geometry exceeds the destination')
    if fill is None and (_spec(specs[2])!=selected or specs[2]['dtype']!=dtype):
        raise ValueError('indexed update requires an exact matching dense source')
    if fill is not None and (type(fill) is not int or attrs['accumulate']):
        raise ValueError('indexed scalar update requires a static payload word')
    rows,updates=prod(shape),prod(selected)
    if rows*updates>1<<18:raise ValueError('indexed update pair comparison exceeds its bounded geometry')
    if attrs['accumulate'] and updates>64:
        raise ValueError('ordered floating updates are bounded to 64 source elements')
    base_axes=[f'D{i}' for i in range(len(shape))]
    index_axes=[f'I{i}' for i in range(len(indices))]
    update_axes=index_axes+base_axes[1:] if vector else index_axes
    sizes=dict(zip(base_axes,shape)) | dict(zip(index_axes,indices))
    if vector:sizes['Tail']=prod(shape[1:])
    elem,word,pad=('f32','i32',4) if dtype=='float32' else ('bf16','i16',8)
    sizes.update(N=rows,M=updates)
    if attrs['accumulate']:sizes['One']=1
    if fill is None and not attrs['accumulate']:sizes.update(P=pad,K=1)
    base_type=f'[{", ".join(base_axes)}]/{elem}'
    params=[f'base: {base_type}',f'indices: [{", ".join(index_axes)}]/i32']
    if fill is None:params.append(f'values: [{", ".join(update_axes)}]/{elem}')
    in_axes=base_axes+index_axes
    params.extend(f'{axis}: Axis' for axis in sizes if axis not in in_axes)
    bindings=', '.join(f'{axis}={n}' for axis,n in sizes.items())
    lines=[f'def indexed_update<{bindings}>({", ".join(params)}) -> {base_type}:']
    lines.extend(f'    assert {axis} == {n}' for axis,n in sizes.items())

    def elemwise(name,tag,reads,expr):
        lines.append(f'    {name}: {tag} = tk.Elementwise(')
        lines.extend(f'        %{i} = read({ref})' for i,ref in enumerate(reads))
        lines.extend([f'        %{len(reads)} = ve.exec({expr})',f'        write.to({tag})','    )'])

    if vector:
        lines.extend(['    row_indices: [I0,Tail]/i32 = tk.TensorOperation(',
                      '        %0 = read(indices, broadcast_to=[I0,Tail])',
                      '        write.to([I0,Tail]/i32)','    )',
                      '    leaf: [M]/i32 = reshape(row_indices)'])
        elemwise('wrapped','[M]/i32',['leaf'],f'%0 +_fxp i{shape[dim]}')
        elemwise('valid','[M]/i32',['leaf','wrapped'],'if %0 < i0 { %1 } else { %0 }')
        leaf='valid'
    else:
        lines.append('    leaf: [M]/i32 = reshape(indices)')
        leaf='leaf'
    source_stride,destination_stride=_strides(selected),_strides(shape)
    offsets=[sum(((index//s)%n)*destination_stride[axis] for axis,(s,n) in enumerate(zip(source_stride,selected))
                 if axis!=dim) for index in range(updates)]
    lines.extend([f'    offsets: [M]/i32 = vector([{", ".join(map(str,offsets))}])',
                  f'    output_positions: [N]/i32 = arange(start=0, {rows})',
                  f'    source_positions: [M]/i32 = arange(start=0, {updates})',
                  '    output_tile: [N,M]/i32 = tk.TensorOperation(',
                  '        %0 = read(output_positions, broadcast_to=[N,M])',
                  '        write.to([N,M]/i32)','    )',
                  f'    flat_base: [N]/{elem} = reshape(base)'])
    elemwise('axis_offset','[M]/i32',[leaf],f'%0 *_i i{destination_stride[dim]}')
    elemwise('destination','[M]/i32',['axis_offset','offsets'],'%0 +_fxp %1')
    elemwise('difference','[N,M]/i32',['output_tile','destination'],'%0 -_fxp %1')
    elemwise('matching_source','[N,M]/i32',['difference','source_positions'],
             'if %0 == i0 { %1 } else { i-1 }')
    lines.extend(['    last: [N]/i32 = tk.ReduceByVe(', '        %0 = read(matching_source)',
                  '        %1 = ve.exec(max_i t[M] %0)','        write.to([N]/i32)','    )',
                  f'    base_words: [N]/{word} = transmute(flat_base)'])
    if attrs['accumulate']:
        lines.append(f'    flat_values: [M]/{elem} = reshape(values)')
        # Preserve ordered duplicate updates. A grouped sum changes outcomes
        # when the destination cancels an early, large source value.
        acc='initial'
        if not attrs['include_self']:
            lines.append('    initial: [N]/f32 = full(0)')
        elif elem=='f32':
            acc='flat_base'
        else:
            elemwise('initial_bits','[N]/i32',['base_words'],'%0 << i16')
            lines.append('    initial: [N]/f32 = transmute(initial_bits)')
        for i in range(updates):
            lines.extend([f'    dest_slice{i}: [One]/i32 = slice(destination, M, {i})',
                          f'    value_slice{i}: [One]/{elem} = slice(flat_values, M, {i})',
                          f'    dest_scalar{i}: []/i32 = reshape(dest_slice{i})',
                          f'    value_scalar{i}: []/{elem} = reshape(value_slice{i})'])
            elemwise(f'position_delta{i}','[N]/i32',['output_positions',f'dest_scalar{i}'],'%0 -_fxp %1')
            elemwise(f'updated{i}','[N]/f32',[acc,f'value_scalar{i}'],'%0 + %1')
            lines.extend([f'    old_bits{i}: [N]/i32 = transmute({acc})',
                          f'    new_bits{i}: [N]/i32 = transmute(updated{i})'])
            elemwise(f'choose_bits{i}','[N]/i32',[f'position_delta{i}',f'new_bits{i}',f'old_bits{i}'],
                     'if %0 == i0 { %1 } else { %2 }')
            acc=f'accumulated{i}'
            lines.append(f'    {acc}: [N]/f32 = transmute(choose_bits{i})')
        updated=acc
        if elem=='bf16':
            elemwise('rounded','[N]/bf16',[acc],'%0 * f1.0')
            updated='rounded'
        lines.append(f'    new_words: [N]/{word} = transmute({updated})')
    elif fill is not None:
        lines.append(f'    new_words: [N]/{word} = full({fill})')
    else:
        elemwise('safe','[N]/i32',['last'],'if %0 < i0 { i0 } else { %0 }')
        loaded=emit_flat_gather(lines,table='values',index='safe',size_axis='M',count_axis='N',
                                pad_axis='P',first_axis='K',dtype=elem,output_axes=['N'],prefix='update_')
        lines.append(f'    new_words: [N]/{word} = transmute({loaded})')
    elemwise('result_words',f'[N]/{word}',['last','base_words','new_words'],
             'if %0 < i0 { %1 } else { %2 }')
    lines.extend([f'    result: [N]/{elem} = transmute(result_words)',
                  f'    y: {base_type} = reshape(result)','    return y'])
    return FunctionalUpdateProgram('\n'.join(lines)+'\n',shape,dtype,_strides(shape))


def _masked_scatter(specs):
    if len(specs)!=3:raise ValueError('masked scatter requires destination, mask and source')
    base,mask,source=specs
    shape=_spec(base);source_shape=_spec(source);dtype=base['dtype']
    count,available=prod(shape),prod(source_shape)
    if (mask['dtype']!='bool' or tuple(mask['shape'])!=shape or tuple(mask['stride'])!=_strides(shape)
            or dtype!=source['dtype'] or available<count or count>32768 or 16*(count+available)>64<<20):
        raise ValueError('masked scatter needs an equal dense mask and enough source elements for every mask')
    tag,word,pad=('f32','i32',4) if dtype=='float32' else ('bf16','i16',8)
    inputs=[f'A{i}' for i in range(len(shape))];values=[f'V{i}' for i in range(len(source_shape))]
    sizes=dict(zip(inputs,shape)) | dict(zip(values,source_shape))
    sizes.update(N=count,S=available,P=pad,K=1)
    dense='['+', '.join(inputs)+']'
    bindings=', '.join(f'{a}={n}' for a,n in sizes.items())
    val='['+', '.join(values)+']'
    lines=[f'def masked_scatter<{bindings}>(base: {dense}/{tag}, indices: {dense}/bool, '
           f'values: {val}/{tag}, N: Axis, S: Axis, P: Axis, K: Axis) -> {dense}/{tag}:']
    lines.extend(f'    assert {a} == {n}' for a,n in sizes.items())
    lines.extend(['    mask: [N]/bool = reshape(indices)', '    bytes: [N]/i8 = transmute(mask)',
                  '    chosen: [N]/i32 = tk.Elementwise(\n        %0 = read(bytes)\n'
                  '        %1 = ve.exec(if %0 != i0 { i1 } else { i0 })\n        write.to([N]/i32)\n    )',
                  '    prefix: [N]/i32 = tk.ReduceByVe(\n        %0 = read(chosen)\n'
                  '        %1 = ve.exec(cumsum t[N] %0)\n        write.to([N]/i32)\n    )',
                  '    previous: [N]/i32 = tk.Elementwise(\n        %0 = read(prefix)\n'
                  '        %1 = ve.exec(%0 -_fxp i1)\n        write.to([N]/i32)\n    )',
                  '    gather_index: [N]/i32 = tk.Elementwise(\n        %0 = read(chosen)\n'
                  '        %1 = read(previous)\n        %2 = ve.exec(if %0 != i0 { %1 } else { i0 })\n'
                  '        write.to([N]/i32)\n    )',
                  f'    flat: [N]/{tag} = reshape(base)',f'    old: [N]/{word} = transmute(flat)'])
    replacement=emit_flat_gather(lines,table='values',index='gather_index',size_axis='S',count_axis='N',
                                 pad_axis='P',first_axis='K',dtype=tag,output_axes=['N'],prefix='source_')
    lines.extend([f'    new: [N]/{word} = transmute({replacement})',
                  f'    blend: [N]/{word} = tk.Elementwise(\n        %0 = read(chosen)\n'
                  '        %1 = read(new)\n        %2 = read(old)\n'
                  f'        %3 = ve.exec(if %0 == i1 {{ %1 }} else {{ %2 }})\n        write.to([N]/{word})\n    )',
                  f'    updated: [N]/{tag} = transmute(blend)',
                  f'    y: {dense}/{tag} = reshape(updated)','    return y'])
    return FunctionalUpdateProgram('\n'.join(lines)+'\n',shape,dtype,_strides(shape))


def compile_indexed_update(specs,attrs,*,artifact_root):
    from .tcl_compiler import compile_source

    program=build(specs,attrs)
    contract={'inputs':[dict(spec,name=name,kind='user_input',user_index=i)
                        for i,(spec,name) in enumerate(zip(specs,('base','indices','values')))],
              'outputs':[{'name':'y','shape':list(program.shape),'dtype':program.dtype,
                          'stride':list(program.output_stride)}],
              'source_identity':{'kind':'checked-indexed-update','attributes':attrs},
              'tcl_rule':'bounded_indexed_update_v1'}
    return compile_source(program.dsl,contract,artifact_root=artifact_root).contract
