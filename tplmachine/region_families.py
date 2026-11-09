"""Typed, static inference regions; public graphs first, optional existing TCL."""
import math
from .io import InputError

FAMILIES={'residual_layer_norm':('official','decomposed'),'residual_gated_mlp':('official','tcl'),
          'attention_qkv':('official','decomposed','tcl')}


def admit_shape(family,shape):
    if family not in FAMILIES or len(shape)!=3 or any(type(x)is not int or x<1 for x in shape):raise InputError('static positive region shape required')
    m,h,n=shape
    if m>16 or max(h,n)>8192:raise InputError('region shape budget exceeded')
    if family=='residual_layer_norm':
        if h!=n:raise InputError('normalization shape uses repeated hidden width')
        estimate=(4*m*h+2*h)*2+m*h*16
    elif family=='attention_qkv':estimate=6*m*h*n+12*m*h*h
    else:estimate=(6*h*n+2*m*h)*2+m*h*16
    if estimate>128*1024**2:raise InputError('region input/scratch budget exceeded before allocation')


def contract(family,args,eps=1e-5):
    from .aten import tensor_spec
    if family not in FAMILIES:raise InputError('unimplemented region family')
    if not math.isfinite(eps) or eps<=0:raise InputError('positive finite epsilon required')
    specs=[tensor_spec(x) for x in args]
    if any(x.requires_grad for x in args) or len({str(x.device) for x in args})!=1:raise InputError('one device and frozen inference inputs required')
    shapes=[s.shape for s in specs]
    if family=='residual_layer_norm':
        if len(shapes)!=4 or len(shapes[0])!=2 or shapes[1]!=shapes[0] or shapes[2:]!=[(shapes[0][-1],)]*2:raise InputError('expected x,residual,weight,bias with2D input')
        output=shapes[0]
    elif family=='residual_gated_mlp':
        if len(shapes)!=4 or len(shapes[0])!=2:raise InputError('expected x,packed gate/up,down,residual')
        if any(len(shapes[i])!=2 for i in (1,2,3)):raise InputError('MLP operands must be2D')
        m,h=shapes[0];twon,k=shapes[1]
        if twon%2 or k!=h or shapes[2]!=(h,twon//2) or shapes[3]!=(m,h):raise InputError('MLP dimensions differ')
        output=(m,h)
    else:
        if len(shapes)!=3 or any(len(s)!=3 for s in shapes):raise InputError('attention requires contiguous batched Q,K-transposed,V')
        b,m,d=shapes[0];bb,dd,n=shapes[1];bbb,nn,v=shapes[2]
        if b!=bb or b!=bbb or d!=dd or n!=nn:raise InputError('attention dimensions differ; no broadcast/mask/cache')
        output=(b,m,v)
    logical=sum(math.prod(s) for s in shapes)*2
    scratch=(shapes[0][0]*shapes[0][1]*shapes[1][2]*12) if family=='attention_qkv' else math.prod(output)*16
    if logical+scratch>128*1024**2:raise InputError('bounded region memory plan exceeded')
    return {'logical_budget_bytes':logical+scratch,'compiler_peak_bytes':None,'family':family,'state':'stateless','eps':eps,'inputs':[{'shape':list(s.shape),'stride':list(s.strides),'dtype':'bfloat16'} for s in specs],
            'output_shape':list(output),'rounding':'BF16 matmul and residual outputs; FP32 normalization/softmax; BF16 probabilities/output'}


def residual_sum(x,r):
    # Public FP32 widening preserves BF16 add rounding and avoids unsupported BF16 Primitive Add.
    return (x.float()+r.float()).to(x.dtype)


def build(family,variant,args,eps=1e-5):
    import torch
    import torch.nn.functional as F
    c=contract(family,args,eps)
    if variant not in FAMILIES[family]:raise InputError('variant not registered for region')
    if variant=='tcl':
        import furiosa.torch as ft
        if family=='attention_qkv':
            from .aten_kernels import bmm
            kernel=ft.TclModule(bmm)
        else:
            from .mlp_kernels import packed
            kernel=ft.TclModule(packed)
    class Region(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if variant=='tcl':self.kernel=kernel
        def forward(self,*v):
            if family=='residual_layer_norm':
                x,r,w,b=v;z=residual_sum(x,r)
                if variant=='official':return F.layer_norm(z,(z.shape[-1],),w,b,eps)
                f=z.float();mean=f.mean(-1,keepdim=True);delta=f-mean
                return (delta*torch.rsqrt((delta*delta).mean(-1,keepdim=True)+eps)*w.float()+b.float()).to(z.dtype)
            if family=='residual_gated_mlp':
                x,gu,down,r=v
                if variant=='tcl':return residual_sum(self.kernel(x,gu,down)[0],r)
                z=F.linear(x,gu);g,u=z.chunk(2,dim=-1)
                activation=F.silu(g.float()).to(g.dtype)
                product=(activation.float()*u.float()).to(g.dtype)
                return residual_sum(F.linear(product,down),r)
            q,kt,value=v
            logits=(self.kernel(q,kt)[0] if variant=='tcl' else torch.bmm(q,kt)).float()/math.sqrt(q.shape[-1])
            if variant=='decomposed':
                ex=torch.exp(logits-logits.amax(-1,keepdim=True));p=ex/ex.sum(-1,keepdim=True)
            else:p=torch.softmax(logits,-1)
            p=p.to(q.dtype)
            return self.kernel(p,value)[0] if variant=='tcl' else torch.bmm(p,value)
    return Region().eval(),c


def compile_region(family,args,variant='official',*,eps=1e-5):
    import torch,furiosa.torch as ft
    from .export import normalize_metadata_assertions
    model,c=build(family,variant,args,eps)
    exported=torch.export.export(model,args,strict=False).run_decompositions();normalize_metadata_assertions(exported)
    # Preserve explicit FP32 arithmetic; no blanket downcast to make a test pass.
    options=ft.config.CompilerConfig(implicit_type_casting=False,implicit_type_casting_all_activation=False)
    return ft.compiler.compile(exported,options),c


def prepare_region(family,example_inputs,*,variant='auto',eps=1e-5,device='furiosa:0'):
    args=tuple(example_inputs);contract(family,args,eps)
    import torch,furiosa.torch as ft
    from .aten_runtime import PreparedGraph
    from .aten import tensor_spec
    ft.config.set_cpu_fallback(False);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single())
    attempts=[]
    for candidate in (FAMILIES[family] if variant=='auto' else (variant,)):
        try:
            compiled,c=compile_region(family,args,candidate,eps=eps);variant=candidate;break
        except Exception as exc:
            text=str(exc);attempts.append({'variant':candidate,'error':text.split('compile error:')[-1][-1200:]})
            if variant!='auto' or not any(k in text.lower() for k in ('not importable','not supported','failed to import')):raise
    else:raise InputError('no public region variant compiled: '+str(attempts))
    program=ft.Runnable(compiled).to(device)
    specs=tuple(tensor_spec(x) for x in args)
    class Bound(torch.nn.Module):
        def forward(self,*v):
            if tuple(tensor_spec(x) for x in v)!=specs or any(str(x.device)!=device or x.requires_grad for x in v):raise InputError('prepared region input contract/device changed')
            y=program(*v);y=y[0] if isinstance(y,(tuple,list)) else y
            if list(y.shape)!=c['output_shape'] or y.dtype!=v[0].dtype or str(y.device)!=device:raise InputError('prepared region output ABI changed')
            return y
    return PreparedGraph(Bound(),{'contract':c,'variant':variant,'npu_execution':'not_run','compilation':'completed','preparation_attempts':attempts})
