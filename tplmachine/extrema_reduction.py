"""Ordered floating extrema with exact bitwise payload and earliest equal value."""

from math import prod

from .reduction_rules import ReductionProgram
from .tcl_layout import _dense, _dim, _shape, _strides, emit_flat_gather

TARGETS = {'aten.amax.default': 'max', 'aten.amin.default': 'min',
           'aten.argmax.default': 'max', 'aten.argmin.default': 'min',
           'aten.max.dim': 'max', 'aten.min.dim': 'min'}
ARG_TARGETS = frozenset(('aten.argmax.default','aten.argmin.default'))
PAIR_TARGETS = frozenset(('aten.max.dim','aten.min.dim'))


def extrema_attributes(node):
    keys = ('dim','keepdim')
    options = dict(zip(keys,node.args[1:]))
    if (not 1 <= len(node.args) <= 3 or set(node.kwargs)-set(keys)
            or options.keys() & node.kwargs.keys()):
        raise ValueError('extrema need static reduction attributes')
    options.update(node.kwargs)
    target=str(node.target)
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
    if len(specs)!=1 or set(attrs)!={'operation','dims','keepdim','result'}:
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
    if 16*(rows*width+rows)>64<<20:
        raise ValueError('extrema gather exceeds the checked tensor budget')
    output = tuple(1 if i in reduced else shape[i] for i in range(len(shape))) if keep else tuple(shape[i] for i in carried)
    element,word,mask,infinity = ('f32','i32',2147483647,2139095040) if dtype=='float32' else ('bf16','i16',32767,32640)
    input_axes = [f'A{i}' for i in range(len(shape))]
    output_axes = [f'O{i}' for i in range(len(output))]
    sizes = dict(zip(input_axes,shape)) | dict(zip(output_axes,output))
    sizes.update(B=rows,W=width)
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

    def maximum(name, source):
        lines.extend([f'    {name}: [B]/i32 = tk.ReduceByVe(',
                      f'        %0 = read({source})','        %1 = ve.exec(max_i t[W] %0)',
                      '        write.to([B]/i32)','    )'])

    table_words='[B,W]/i32'
    elementwise('magnitude',table_words,'bits',expr=f'%0 &_i i{mask}')
    elementwise('negative',table_words,'magnitude',expr='i0 -_fxp %0')
    left,right = (1,2) if operation=='max' else (2,1)
    elementwise('ordered_key',table_words,'bits','negative','magnitude',
                expr=f'if %0 < i0 {{ %{left} }} else {{ %{right} }}')
    elementwise('key',table_words,'magnitude','ordered_key',
                expr=f'if %0 > i{infinity} {{ i2147483647 }} else {{ %1 }}')
    maximum('winner','key')
    elementwise('difference',table_words,'key','winner',expr='%0 -_fxp_sat %1')
    lines.append(f'    positions: [W]/i32 = arange(start=0, {width})')
    elementwise('priority','[W]/i32','positions',expr=f'i{width-1} -_fxp %0')
    elementwise('equal_priority',table_words,'difference','priority',expr='if %0 == i0 { %1 } else { i-1 }')
    maximum('first','equal_priority')
    elementwise('position','[B]/i32','first',expr=f'i{width-1} -_fxp %0')
    selected='position'
    if result=='value':
        lines.append(f'    row: [B]/i32 = arange(start=0, {rows})')
        elementwise('base','[B]/i32','row',expr=f'%0 *_i i{width}')
        elementwise('offsets','[B]/i32','base','position',expr='%0 +_fxp %1')
        selected=emit_flat_gather(lines,table='table',index='offsets',size_axis='V',count_axis='B',
                                 pad_axis='P',first_axis='K',dtype=element,output_axes=['B'],prefix='g_')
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
