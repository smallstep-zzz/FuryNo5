"""Compile finite public value kernels; no model names or host computation."""
from math import prod


def conv1d_geometry(specs,attrs):
    if len(specs) not in (2,3) or any(s['dtype']!='bfloat16' for s in specs):raise ValueError('Conv1d requires BF16 input/weight/optional bias')
    if set(attrs)!={'stride','padding','dilation','groups'} or any(type(v) is not int for v in attrs.values()):raise ValueError('Conv1d needs static integer attributes')
    if attrs['groups']!=1 or attrs['padding']!=1:
        from .tcl_conv1d import depthwise_conv1d_geometry
        return depthwise_conv1d_geometry(specs,attrs)
    if attrs['stride'] not in (1,2) or attrs['padding']!=1 or attrs['dilation']!=1 or attrs['groups']!=1:raise ValueError('qualified Conv1d is K3/pad1/dilation1/groups1/stride1-or-2')
    x,w=(s['shape'] for s in specs[:2])
    if len(x)!=3 or len(w)!=3 or w[1]!=x[1] or w[2]!=3 or x[2]<3 or (len(specs)==3 and specs[2]['shape']!=[w[0]]):raise ValueError('qualified Conv1d input/weight/bias geometry differs')
    b,c,t=x;o=w[0];u=(t-1)//attrs['stride']+1
    if b*c*3*u*2>128<<20:raise ValueError('Conv1d packing exceeds 128MiB')
    return {'B':b,'C':c,'T':t,'O':o,'K':3,'U':u,'TP':t+1,'One':1,'Rest':u-1,'Step':attrs['stride'],'F':c*3},[b,o,u]


def compile_value(kind,specs,attrs,*,artifact_root=None):
    if sum(prod(v['shape'])*8 for v in specs)>128<<20:
        # Same shape always fails, so split retry may cut the node (conv2d: output channels).
        from .edf_export import EDFExportError
        error=EDFExportError('VALUE_INPUT_BUDGET','value kernel input budget exceeded');error.deterministic=True
        raise error
    import furiosa.tcl as tcl
    from . import tcl_primitives as kernels
    from .tcl_compiler import compile_source
    from .tcl_layout import _strides
    if kind=='partial_rope':
        if attrs:raise ValueError('partial RoPE has no implicit options')
        if len(specs)!=3 or any(s['dtype']!='bfloat16' for s in specs):raise ValueError('partial RoPE needs three BF16 tensors')
        x,c,s=(v['shape'] for v in specs)
        if len(x)!=4 or len(c)!=3 or c!=s or c[:2]!=[x[0],x[2]]:raise ValueError('partial RoPE shape/broadcast mismatch')
        b,h,t,d=x;r=c[-1]
        if not 0<r<d or r%2:raise ValueError('partial RoPE needs a positive even rotated prefix smaller than the head')
        dims={'B':b,'H':h,'T':t,'D':d,'R':r,'Half':r//2,'Rest':d-r};kernel=kernels.partial_rope
        shape=x;dtype='bfloat16'
    elif kind=='conv1d':
        from .tcl_conv1d import build_conv1d
        dims,shape=conv1d_geometry(specs,attrs);dtype='bfloat16';kernel=None
    elif kind=='conv2d':
        from .tcl_conv2d import build_conv2d,conv2d_geometry
        dims,shape=conv2d_geometry(specs,attrs);dtype=specs[0]['dtype'];kernel=None
    elif kind=='iota':
        if specs or set(attrs)!={'length','dtype'} or type(attrs['length']) is not int or not 0<attrs['length']<=1048576:
            raise ValueError('iota needs no tensor inputs and a bounded positive length')
        dtype=attrs['dtype']
        if dtype not in ('int32','int64'):raise ValueError('iota requires explicit int32/int64')
        dims={'N':attrs['length']};kernel=kernels.iota_i32 if dtype=='int32' else kernels.iota_i64;shape=[attrs['length']]
    else:raise ValueError('unknown value kernel')
    if any(any(type(n) is not int or n<1 for n in v['shape']) or tuple(v['stride'])!=_strides(v['shape']) for v in specs):
        raise ValueError('value kernel inputs must be positive static dense tensors')
    if kind=='conv1d':source=build_conv1d(dims,bias=len(specs)==3)
    elif kind=='conv2d':source=build_conv2d(dims,bias=len(specs)==3,dtype=dtype)
    else:
        specialized=tcl.specialize_kernel(kernel,dims)
        source=(specialized if isinstance(specialized,tcl.Kernel) else tcl.Kernel.from_edsl(specialized)).dsl
    output={'name':'y','shape':list(shape),'stride':list(_strides(shape)),'dtype':dtype}
    base={'inputs':[dict(v,name=f'p{i}',kind='user_input',user_index=i) for i,v in enumerate(specs)],
          'outputs':[output],'source_identity':{'kind':'public-value-kernel','operation':kind,'dimensions':dims},'tcl_rule':kind+'_v1'}
    return compile_source(source,base,artifact_root=artifact_root).contract
