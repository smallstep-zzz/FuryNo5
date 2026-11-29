"""Bounded diagnostic partitioning: official Runnable leaves, no model CPU fallback."""
import hashlib,json,time
from pathlib import Path


def prepare(model,inputs,*,artifact_root,device,partition_size,spatial_convolutions=False,defer_device=False,preserve_ops=(),rewrites=()):
    import operator
    import torch,furiosa.torch as ft
    from torch.fx.passes.split_module import split_module
    from torch.utils import _pytree
    from .public_decompositions import inference_decompositions,inference_batch_norm,lower_boolean_casts
    from .export import normalize_metadata_assertions
    from .edf_export import bind_exported,_tensor
    from .direct_runtime import _sdk_versions
    if type(partition_size)!=int or not 1<=partition_size<=256:raise ValueError('partition_size must be 1..256')
    ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False)
    table=inference_decompositions(preserve_ops)
    table.update(torch._decomp.get_decompositions([torch.ops.aten.linalg_vector_norm.default]))
    table[torch.ops.aten._native_batch_norm_legit_no_training.default]=inference_batch_norm
    from . import semantic_ops
    started=time.monotonic();ep=torch.export.export(model.eval(),tuple(inputs),strict=False)
    semantic=semantic_ops.apply(ep,preserve_ops,rewrites);ep=ep.run_decompositions(table)
    lower_boolean_casts(ep)
    if spatial_convolutions:
        from .spatial_convolution import lower_spatial_convolutions
        ep,_=lower_spatial_convolutions(ep,inputs,table)
    normalize_metadata_assertions(ep);binding=bind_exported(ep,tuple(inputs))
    count=0
    def choose(node):
        nonlocal count
        result=count//partition_size;count+=1;return result
    graph=split_module(ep.graph_module,ep.graph_module,choose)
    for node in graph.graph.nodes:
        if node.op not in ('placeholder','call_module','output') and not(node.op=='call_function' and node.target is operator.getitem):
            raise ValueError('uncompiled root tensor operation: '+str(node.target))
    calls={}
    class Capture(torch.fx.Interpreter):
        def call_module(self,target,args,kwargs):
            if kwargs or any(not isinstance(v,torch.Tensor) for v in args):raise ValueError('partition requires flat tensor inputs')
            calls[target]=args;return super().call_module(target,args,kwargs)
    with torch.inference_mode():Capture(graph).run(*binding.runtime_args)
    if len(calls)>256:raise ValueError('partition count exceeds bounded diagnostic budget')
    identity=hashlib.sha256(json.dumps({'bindings':binding.contract,'sdk':_sdk_versions(),'partition_size':partition_size,**({'preserved_ops':semantic['preserved_ops']} if semantic['preserved_ops'] else {}),**({'rewrites':sorted(set(rewrites))} if rewrites else {})},sort_keys=True).encode()).hexdigest()
    root=Path(artifact_root)/'runnable_plans'/identity;root.mkdir(parents=True,exist_ok=True)
    programs={};trees={};parts=[];export_s=time.monotonic()-started;started=time.monotonic()
    allow_casts=any(p.dtype==torch.bfloat16 for p in model.parameters()) and not any(p.dtype==torch.float32 for p in model.parameters())
    for name,args in calls.items():
        part=graph.get_submodule(name);sub=torch.export.export(part,args,strict=False).run_decompositions(table);lower_boolean_casts(sub);normalize_metadata_assertions(sub)
        try:compiled=ft.compiler.compile(sub,ft.config.CompilerConfig(implicit_type_casting=allow_casts,implicit_type_casting_all_activation=False))
        except Exception as exc:
            nodes=[{'name':n.name,'op':str(n.target),'shape':str(n.meta.get('val',''))[:140],'dtype':str(getattr(n.meta.get('val'),'dtype',None)),'args':str(n.args)[:140],'kwargs':str(n.kwargs)[:140],'source':str(n.meta.get('stack_trace','')).splitlines()[-1:]} for n in sub.graph.nodes if n.op=='call_function']
            (root/'first_failure.json').write_text(json.dumps({'partition':name,'operators':nodes,'error':str(exc).split('compile error:')[-1][:2000]},indent=2));raise
        raw=bytes(compiled.serialize());path=root/(name+'.runnable')
        if path.exists() and path.read_bytes()!=raw:raise RuntimeError('partition artifact integrity conflict')
        path.write_bytes(raw);programs[name]=compiled;trees[name]=sub.call_spec.out_spec
        parts.append({'name':name,'sha256':hashlib.sha256(raw).hexdigest(),'operators':len([n for n in sub.graph.nodes if n.op=='call_function'])})
        (root/'progress.json').write_text(json.dumps({'compiled_parts':len(parts),'total_parts':len(calls)}))
    manifest={'artifact_kind':'sdk-runnable-plan','bindings':binding.contract,'parts':parts,'sdk':_sdk_versions(),'cpu_fallback':False,'npu_execution':'not_run'}
    (root/'plan.json').write_text(json.dumps(manifest,indent=2))
    report={**manifest,'artifact_path':str(root/'plan.json'),'export_s':export_s,'compile_s':time.monotonic()-started,'partition_size':partition_size}
    resident=[];active=False
    class Leaf(torch.nn.Module):
        def __init__(self,name):super().__init__();self.name=name;self.program=ft.Runnable(programs[name]).to(device)
        def forward(self,*args):
            from furiosa.torch.profiler import RecordFunction
            with RecordFunction('direct_partition::'+self.name,propagate=True):values=self.program(*args)
            if not isinstance(values,(list,tuple)):values=[values]
            return _pytree.tree_unflatten(list(values),trees[self.name])
    class Runtime:
        closed=False
        def __init__(self):self.report=report
        def activate(self):
            nonlocal active,resident
            if self.closed:raise RuntimeError('direct model is closed')
            if active:return self
            start=time.monotonic();resident=[x.to(device) if s['kind']!='user_input' else None for x,s in zip(binding.runtime_args,binding.contract['inputs'])]
            for name in programs:graph.set_submodule(name,Leaf(name))
            active=True;report['device_load_s']=time.monotonic()-start;return self
        def __call__(self,*values):
            if self.closed:raise RuntimeError('direct model is closed')
            if len(values)!=len(inputs):raise ValueError('input arity changed')
            self.activate();args=[]
            for fixed,spec in zip(resident,binding.contract['inputs']):
                if spec['kind']=='user_input':
                    x=values[spec['user_index']];actual=_tensor(x,spec['name'])
                    if any(actual[k]!=spec[k] for k in ('shape','dtype','stride')):raise ValueError('input contract changed')
                    args.append(x.to(device))
                else:args.append(fixed)
            result=graph(*args)
            return tuple(x.cpu() for x in _pytree.tree_flatten(result)[0])
        def close(self):
            nonlocal resident,graph,binding
            resident=[];graph=None;binding=None;programs.clear();calls.clear();self.closed=True
        def __enter__(self):return self
        def __exit__(self,*args):self.close()
    runtime=Runtime()
    if not defer_device:runtime.activate()
    return runtime
