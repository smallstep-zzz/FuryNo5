"""Ordered floating extrema with exact bitwise payload and earliest equal value."""

from math import prod

from .reduction_rules import ReductionProgram
from .tcl_layout import _dense, _dim, _shape, _strides, emit_flat_gather

TARGETS = {'aten.amax.default': 'max', 'aten.amin.default': 'min',
           'aten.argmax.default': 'max', 'aten.argmin.default': 'min',
           'aten.max.dim': 'max', 'aten.min.dim': 'min',
           'aten.sort.default':'sort','aten.topk.default':'topk'}
ARG_TARGETS = frozenset(('aten.argmax.default','aten.argmin.default'))
RANK_TARGETS = frozenset(('aten.sort.default','aten.topk.default'))
PAIR_TARGETS = frozenset(('aten.max.dim','aten.min.dim')) | RANK_TARGETS


def extrema_attributes(node):
    target=str(node.target)
    if target in RANK_TARGETS:
        from .proposal_selection import _arguments

        if target=='aten.topk.default':
            _,count,dim,descending,ordered=_arguments(node,('self','k','dim','largest','sorted'),
                {'dim':-1,'largest':True,'sorted':True})
            if type(ordered) is not bool or type(count) is not int or count<1:
                raise ValueError('TopK requires a positive static selection size')
        else:
            _,dim,descending=_arguments(node,('self','dim','descending'),{'dim':-1,'descending':False})
            count='all'
        if type(dim) is not int or type(descending) is not bool:
            raise ValueError('rank selection needs a static dimension and order')
        return {'operation':'max' if descending else 'min','dims':[dim], 'keepdim':False,
                'result':'value','count':count}
    keys = ('dim','keepdim')
    options = dict(zip(keys,node.args[1:]))
    if (not 1 <= len(node.args) <= 3 or set(node.kwargs)-set(keys)
            or options.keys() & node.kwargs.keys()):
        raise ValueError('extrema need static reduction attributes')
    options.update(node.kwargs)
    dims=options.get('dim',[])
    if target in ARG_TARGETS | PAIR_TARGETS:
        if type(dims) is int:
            dims=[dims]
        elif target in ARG_TARGETS and (dims is None or 'dim' not in options):
            dims=[]
        else:
            raise ValueError('indexed extrema need one static dimension or all axes')
    return {'operation':TARGETS[target], 'dims':dims,
            'keepdim':options.get('keepdim',False),
            'result':'index' if target in ARG_TARGETS else 'value'}


def build_extrema(specs, attrs):
    if len(specs)!=1 or set(attrs)-{'count'}!={'operation','dims','keepdim','result'}:
        raise ValueError('extrema need one tensor and static attributes')
    spec=specs[0]
    shape=_shape(spec['shape'])
    dtype=spec['dtype']
    dims=attrs['dims']
    keep=attrs['keepdim']
    operation=attrs['operation']
    result=attrs['result']
    if (not 1<=len(shape)<=5 or len(spec['stride'])!=len(shape) or not _dense(shape,spec['stride'])
            or dtype not in ('float32','bfloat16') or type(keep) is not bool
            or operation not in ('min','max') or result not in ('value','index')
            or not isinstance(dims,(list,tuple))):
        raise ValueError('extrema need dense BF16/FP32 and static reduction axes')
    reduced = sorted(_dim(dim,len(shape)) for dim in (dims or range(len(shape))))
    if len(reduced)!=len(set(reduced)):
        raise ValueError('duplicate extrema axes')
    carried = [i for i in range(len(shape)) if i not in reduced]
    rows,width = prod(shape[i] for i in carried),prod(shape[i] for i in reduced)
    ranked='count' in attrs
    count=attrs.get('count',1)
    if count=='all':count=width
    if ranked and (reduced!=[len(shape)-1] or keep or type(count) is not int or not 1<=count<=width
                   or rows*width*width>1<<18):
        raise ValueError('rank selection needs a bounded dense final axis')
    if 16*(rows*width+rows*count)>64<<20:
        raise ValueError('extrema gather exceeds the checked tensor budget')
    output = tuple(1 if i in reduced else shape[i] for i in range(len(shape))) if keep else tuple(shape[i] for i in carried)
    if ranked:
        output=tuple(count if i in reduced else n for i,n in enumerate(shape))
    element,word,mask,infinity = ('f32','i32',2147483647,2139095040) if dtype=='float32' else ('bf16','i16',32767,32640)
    input_axes = [f'A{i}' for i in range(len(shape))]
    output_axes = [f'O{i}' for i in range(len(output))]
    sizes = dict(zip(input_axes,shape)) | dict(zip(output_axes,output))
    sizes.update(B=rows,W=width)
    if ranked:
        sizes.update(J=width,C=count,N=rows*count)
    if result=='value':
        sizes.update(V=rows*width,P=4 if dtype=='float32' else 8,K=1)
    def typed(axes,typ=element):
        return '['+', '.join(axes)+']/'+typ

    ordered=typed([input_axes[i] for i in carried+reduced])
    lines=[f'    ordered: {ordered} = tk.TensorOperation(',
           '        %0 = read(x)',f'        write.to({ordered})','    )',
           f'    table: [B,W]/{element} = reshape(ordered)',
           f'    bits: [B,W]/{word} = transmute(table)']

    def elementwise(name, typ, *reads, expr):
        lines.append(f'    {name}: {typ} = tk.Elementwise(')
        lines.extend(f'        %{i} = read({v})' for i,v in enumerate(reads))
        lines.extend([f'        %{len(reads)} = ve.exec({expr})',f'        write.to({typ})','    )'])

    def reduce(name,source,axis,tag='[B]/i32',instruction='max_i'):
        lines.extend([f'    {name}: {tag} = tk.ReduceByVe(',
                      f'        %0 = read({source})',f'        %1 = ve.exec({instruction} t[{axis}] %0)',
                      f'        write.to({tag})','    )'])

    def broadcast(name,source,geometry):
        lines.extend([f'    {name}: {geometry}/i32 = tk.TensorOperation(',
                      f'        %0 = read({source}, broadcast_to={geometry})',
                      f'        write.to({geometry}/i32)','    )'])

    table_words='[B,W]/i32'
    elementwise('magnitude',table_words,'bits',expr=f'%0 &_i i{mask}')
    elementwise('negative',table_words,'magnitude',expr='i0 -_fxp %0')
    left,right = (1,2) if operation=='max' else (2,1)
    elementwise('ordered_key',table_words,'bits','negative','magnitude',
                expr=f'if %0 < i0 {{ %{left} }} else {{ %{right} }}')
    nan_priority='i-2147483648' if ranked and operation=='min' else 'i2147483647'
    elementwise('key',table_words,'magnitude','ordered_key',
                expr=f'if %0 > i{infinity} {{ {nan_priority} }} else {{ %1 }}')
    position_tag='[B,C]' if ranked else '[B]'
    if ranked:
        lines.append(f'    positions: [W]/i32 = arange(start=0, {width})')
        lines.append('    other: [B,J]/i32 = reshape(key)')
        lines.append('    other_position: [J]/i32 = reshape(positions)')
        pair='[B,W,J]'
        broadcast('candidate','key',pair)
        broadcast('candidate_position','positions','[W,J]')
        elementwise('difference',pair+'/i32','candidate','other',expr='%0 -_fxp_sat %1')
        elementwise('distance','[W,J]/i32','candidate_position','other_position',expr='%0 -_fxp %1')
        elementwise('tie','[W,J]/f32','distance',expr='if %0 > i0 { f1.0 } else { f0.0 }')
        elementwise('before',pair+'/f32','difference','tie',
                    expr='if %0 < i0 { f1.0 } else { if %0 == i0 { %1 } else { f0.0 } }')
        reduce('rank','before','J','[B,W]/f32','+')
        lines.append(f'    desired: [C]/i32 = arange(start=0, {count})')
        elementwise('rank_integer','[B,W]/i32','rank',expr='%0 to_i31')
        broadcast('rank_tile','rank_integer','[B,C,W]')
        elementwise('rank_difference','[B,C,W]/i32','rank_tile','desired',expr='%0 -_fxp %1')
        elementwise('selected_position','[B,C,W]/i32','rank_difference','positions',
                    expr='if %0 == i0 { %1 } else { i-1 }')
        reduce('position','selected_position','W',position_tag+'/i32')
    else:
        reduce('winner','key','W')
        elementwise('difference',table_words,'key','winner',expr='%0 -_fxp_sat %1')
        lines.append(f'    positions: [W]/i32 = arange(start=0, {width})')
        elementwise('priority','[W]/i32','positions',expr=f'i{width-1} -_fxp %0')
        elementwise('equal_priority',table_words,'difference','priority',expr='if %0 == i0 { %1 } else { i-1 }')
        reduce('first','equal_priority','W')
        elementwise('position','[B]/i32','first',expr=f'i{width-1} -_fxp %0')
    selected='position'
    if result=='value':
        lines.append(f'    row: [B]/i32 = arange(start=0, {rows})')
        elementwise('base','[B]/i32','row',expr=f'%0 *_i i{width}')
        operands=('position','base') if ranked else ('base','position')
        elementwise('offsets',position_tag+'/i32',*operands,expr='%0 +_fxp %1')
        index,count_axis,out='offsets','B',['B']
        if ranked:
            lines.append('    offsets_flat: [N]/i32 = reshape(offsets)')
            index,count_axis,out='offsets_flat','N',['B','C']
        selected=emit_flat_gather(lines,table='table',index=index,size_axis='V',count_axis=count_axis,
                                 pad_axis='P',first_axis='K',dtype=element,output_axes=out,prefix='g_')
    output_type=typed(output_axes,element if result=='value' else 'i32')
    lines.extend([f'    y: {output_type} = reshape({selected})','    return y'])
    bindings=', '.join(f'{a}={n}' for a,n in sizes.items())
    params=', '.join([f'x: {typed(input_axes)}',*(f'{a}: Axis' for a in sizes if a not in input_axes)])
    source=f'def extrema<{bindings}>({params}) -> {output_type}:\n'
    source+=''.join(f'    assert {a} == {n}\n' for a,n in sizes.items())
    return ReductionProgram(source+'\n'.join(lines)+'\n',output,dtype if result=='value' else 'int32')


def compile_extrema(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    program=build_extrema(specs,attrs)
    contract={'inputs':[dict(specs[0],name='x',kind='user_input',user_index=0)],
              'outputs':[{'name':'y','shape':list(program.shape),'dtype':program.dtype,
                          'stride':list(_strides(program.shape))}],
              'source_identity':{'kind':'ordered-floating-extrema','attributes':attrs},
              'tcl_rule':'ordered_float_extrema_v1'}
    return compile_source(program.dsl,contract,artifact_root=artifact_root).contract


def normalize_rank_axes(exported):
    """Move a non-final sort/topk axis last so the verified final-axis rule applies.

    permute -> contiguous clone -> final-axis rank selection -> inverse permute.
    The single fused permuted-read kernel exceeded compiler planning on RNGD.
    """
    import torch
    from operator import getitem
    from torch.export.graph_signature import TensorArgument
    from dataclasses import replace

    aten, graph, changes = torch.ops.aten, exported.graph, []
    specs = exported.graph_signature.output_specs
    for node in list(graph.nodes):
        if node.op != 'call_function' or str(node.target) not in RANK_TARGETS:
            continue
        try:
            dim = extrema_attributes(node)['dims'][0]
        except ValueError:
            continue
        source, value = node.args[0], node.args[0].meta.get('val')
        if (not isinstance(value, torch.Tensor) or value.ndim < 2 or not -value.ndim <= dim < value.ndim
                or _dim(dim, value.ndim) == value.ndim - 1
                or any(user.target is not getitem for user in node.users)):
            continue
        dim = _dim(dim, value.ndim)
        order = [i for i in range(value.ndim) if i != dim] + [dim]
        inverse = [order.index(i) for i in range(value.ndim)]

        def emit(op, args, kwargs=None, val=None):
            out = graph.call_function(op, args, kwargs or {})
            out.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            out.meta['val'] = val
            return out
        with graph.inserting_before(node):
            moved = emit(aten.permute.default, (source, order), val=value.permute(order))
            dense = emit(aten.clone.default, (moved,), {'memory_format': torch.contiguous_format},
                         val=value.permute(order).contiguous())
        fields = ('self', 'k', 'dim', 'largest', 'sorted') if 'topk' in str(node.target) else ('self', 'dim', 'descending')
        options = {'descending': False, 'largest': True, 'sorted': True} | dict(zip(fields, node.args))
        options.update(node.kwargs, self=dense, dim=-1)
        node.args, node.kwargs = tuple(options[field] for field in fields), {}
        node.meta['val'] = node.target(dense.meta['val'], *node.args[1:])
        for user in [u for u in node.users if u.users]:  # export keeps unused projections
            projected = node.meta['val'][user.args[1]]
            user.meta['val'] = projected
            with graph.inserting_after(user):
                back = emit(aten.permute.default, (user, inverse), val=projected.permute(inverse))
            user.replace_all_uses_with(back, delete_user_cb=lambda consumer: consumer is not back)
            for index, spec in enumerate(specs):
                if isinstance(spec.arg, TensorArgument) and spec.arg.name == user.name:
                    specs[index] = replace(spec, arg=TensorArgument(back.name))
        changes.append({'node': node.name, 'dim': dim, 'order': order})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes
