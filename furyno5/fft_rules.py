"""Small real-input transforms with a physical FP32 complex output boundary."""

from math import cos,pi,prod,sin,sqrt
import struct

from .reduction_rules import ReductionProgram
from .tcl_layout import _shape,_strides


def fft_attributes(node):
    from .proposal_selection import _arguments

    operand,dims,norm,onesided=_arguments(node,('self','dim','normalization','onesided'))
    if (not isinstance(dims,(tuple,list)) or len(dims)!=1 or type(dims[0]) is not int
            or type(norm) is not int or norm not in (0,1,2) or type(onesided) is not bool):
        raise ValueError('real FFT requires one static axis and a known normalization')
    return operand,{'axis':dims[0],'normalization':norm,'onesided':onesided}


def geometry(spec,attrs):
    if set(attrs)!={'axis','normalization','onesided'}:raise ValueError('invalid real FFT attributes')
    shape=_shape(spec['shape']);width=shape[-1]
    if (not 1<=len(shape)<=5 or spec['dtype']!='float32' or tuple(spec['stride'])!=_strides(shape)
            or type(attrs['axis']) is not int or attrs['axis'] not in (-1,len(shape)-1)
            or type(attrs['normalization']) is not int or attrs['normalization'] not in (0,1,2)
            or type(attrs['onesided']) is not bool or not 2<=width<=64
            or prod(shape)*width*2>1<<18):
        raise ValueError('real FFT needs a bounded dense FP32 final axis')
    return shape,(*shape[:-1],width//2+1 if attrs['onesided'] else width,2)


def prepare_fft_return(exported):
    from copy import deepcopy
    import torch
    from torch.export.graph_signature import OutputKind,OutputSpec,TensorArgument

    from .graph_capture import _with_graph

    signature=exported.graph_signature
    if len(signature.output_specs)!=1 or signature.output_specs[0].kind!=OutputKind.USER_OUTPUT:
        return exported,[]
    output=next(n for n in exported.graph.nodes if n.op=='output')
    node,=output.args[0]
    if (not isinstance(node,torch.fx.Node) or node.target!=torch.ops.aten._fft_r2c.default
            or set(node.users)!={output}):
        return exported,[]
    try:
        operand,attrs=fft_attributes(node)
        inp=operand.meta['val'];result=node.meta['val']
        _,physical=geometry({'shape':inp.shape,'stride':inp.stride(),
                             'dtype':str(inp.dtype).removeprefix('torch.')},attrs)
        if (result.dtype!=torch.complex64 or tuple(result.shape)!=physical[:-1] or not result.is_contiguous()):
            return exported,[]
    except (AttributeError,TypeError,ValueError,KeyError):
        return exported,[]
    graph=deepcopy(exported.graph)
    signature=deepcopy(signature)
    nodes={n.name:n for n in graph.nodes}
    with graph.inserting_before(nodes[output.name]):
        packed=graph.call_function(torch.ops.aten.view_as_real.default,(nodes[node.name],))
        packed.meta['val']=torch.view_as_real(result)
    nodes[output.name].args=((packed,),)
    signature.output_specs[:]=[OutputSpec(OutputKind.USER_OUTPUT,TensorArgument(packed.name),None)]
    return _with_graph(exported,graph,signature),[{'kind':'complex_view','source':packed.name}]


def build_fft(specs,attrs):
    if len(specs)!=1:raise ValueError('real FFT needs one input')
    shape,output=geometry(specs[0],attrs)
    rows,width,frequencies=prod(shape[:-1]),shape[-1],output[-2]
    multiplier=(1.,1/sqrt(width),1/width)[attrs['normalization']]

    def weight(frequency,lane,index):
        phase=(frequency*index)%width
        quarter,left=divmod(phase*4,width)
        if left==0:
            unit=((1.,0.),(0.,-1.),(-1.,0.),(0.,1.))[quarter][lane]
        else:
            angle=2*pi*phase/width
            unit=cos(angle) if lane==0 else -sin(angle)
        return struct.unpack('!i',struct.pack('!f',unit*multiplier))[0]

    # An aligned full frequency tile avoids an odd-width reduction tactic.
    words=', '.join(str(weight(f,l,w)) for f in range(width) for l in (0,1) for w in range(width))
    inp=[f'A{i}' for i in range(len(shape))];out=[f'Y{i}' for i in range(len(output))]
    sizes=dict(zip(inp,shape)) | dict(zip(out,output)) | {'B':rows,'W':width,'F':width,'Two':2}
    if frequencies!=width:sizes['Half']=frequencies
    input_type=f'[{", ".join(inp)}]/f32';output_type=f'[{", ".join(out)}]/f32'
    params=', '.join([f'x: {input_type}',*(f'{a}: Axis' for a in sizes if a not in inp)])
    bindings=', '.join(f'{a}={n}' for a,n in sizes.items())
    fixed=''.join(f'    assert {a} == {n}\n' for a,n in sizes.items())
    source=f'''def real_fourier<{bindings}>({params}) -> {output_type}:
{fixed}    rows: [B,W]/f32 = reshape(x)
    words: [F,Two,W]/i32 = vector([{words}])
    twiddles: [F,Two,W]/f32 = transmute(words)
    tiles: [B,F,Two,W]/f32 = tk.TensorOperation(
        %0 = read(rows, broadcast_to=[B,F,Two,W])
        write.to([B,F,Two,W]/f32)
    )
    products: [B,F,Two,W]/f32 = tk.Elementwise(
        %0 = read(tiles)
        %1 = read(twiddles)
        %2 = ve.exec(%0 * %1)
        write.to([B,F,Two,W]/f32)
    )
    terms: [B,F,Two,W]/f32 = tk.Elementwise(
        %0 = read(products)
        %1 = read(twiddles)
        %2 = ve.exec(if %1 == f0.0 {{ f0.0 }} else {{ %0 }})
        write.to([B,F,Two,W]/f32)
    )
    transformed: [B,F,Two]/f32 = tk.ReduceByVe(
        %0 = read(terms)
        %1 = ve.exec(+ t[W] %0)
        write.to([B,F,Two]/f32)
    )
'''
    value='transformed'
    if frequencies!=width:
        source+='''    half: [B,Half,Two]/f32 = slice(transformed, F, 0)
    dense: [B,Half,Two]/f32 = tk.TensorOperation(
        %0 = read(half)
        write.to([B,Half,Two]/f32)
    )
'''
        value='dense'
    source+=f'    y: {output_type} = reshape({value})\n    return y\n'
    return ReductionProgram(source,output,'float32')


def compile_real_fft(specs,attrs,*,artifact_root):
    from .tcl_compiler import compile_source

    program=build_fft(specs,attrs)
    contract={'inputs':[dict(specs[0],name='x',kind='user_input',user_index=0)],
              'outputs':[{'name':'y','shape':list(program.shape),'stride':list(_strides(program.shape)),
                          'dtype':program.dtype}],
              'source_identity':{'kind':'bounded-real-dft','attributes':attrs},
              'tcl_rule':'fp32_real_dft_complex_pair_v1'}
    return compile_source(program.dsl,contract,artifact_root=artifact_root).contract
