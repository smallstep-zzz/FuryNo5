"""Bounded CPU compile cohort, then exclusive numerical/trace probes on server25."""
import argparse,concurrent.futures,json,os,time,traceback
from pathlib import Path
os.environ.update(RAYON_NUM_THREADS='4',OMP_NUM_THREADS='4',FURIOSA_TORCH_PROFILE='trace')

CASES=[(kind,dtype) for kind in ('conv2d','depthwise_conv1d','layer_norm','max_pool','avg_pool','log1p') for dtype in ('float32','bfloat16')]

def fixture(kind,dtype):
    import torch
    from torch import nn
    torch.manual_seed(417);torch.set_num_threads(2);dtype=getattr(torch,dtype)
    if kind=='conv2d':model=nn.Conv2d(3,8,3,padding=1);x=torch.randn(1,3,32,32)
    elif kind=='conv2d_real':model=nn.Conv2d(3,64,7,stride=2,padding=3,bias=False);x=torch.randn(1,3,224,224)
    elif kind=='patchify':model=nn.Conv2d(3,192,16,stride=16);x=torch.randn(1,3,224,224)
    elif kind=='spatial_real':
        from tplmachine.spatial_convolution import convolution_as_matmul
        class Spatial(nn.Conv2d):
            def forward(self,x):return convolution_as_matmul(x,self.weight,self.bias,self.stride,self.padding,self.dilation,False,[0,0],self.groups)
        model=Spatial(3,64,7,stride=2,padding=3,bias=False);x=torch.randn(1,3,224,224)
    elif kind=='depthwise_conv1d':model=nn.Conv1d(64,64,3,groups=64,padding=1);x=torch.randn(1,64,16)
    elif kind=='layer_norm':model=nn.LayerNorm(192,eps=1e-12);x=torch.randn(1,197,192)
    elif kind=='max_pool':model=nn.MaxPool2d(3,stride=2,padding=1);x=torch.randn(1,8,32,32)
    elif kind=='max_pool_values':
        from tplmachine.spatial_convolution import max_pool_values
        class Pool(nn.Module):
            def forward(self,x):return max_pool_values(x,[3,3],[2,2],[1,1],[1,1],False)
        model=Pool();x=torch.randn(1,8,32,32)
    elif kind=='avg_pool':model=nn.AdaptiveAvgPool2d((1,1));x=torch.randn(1,8,7,7)
    elif kind=='bool_cast':
        class BoolCast(nn.Module):
            def forward(self,x):return x.to(torch.bool)
        model=BoolCast();x=torch.randn(1,16);x[:,::2]=0
    else:
        class Log1p(nn.Module):
            def forward(self,x):return torch.log1p(x)
        model=Log1p();x=torch.rand(1,16,16)*5
    model=model.eval().to(dtype)
    for p in model.parameters():p.requires_grad_(False)
    return model,(x.to(dtype),)

def compile_case(case,root):
    import contextlib
    kind,dtype=case;path=Path(root)/(kind+'-'+dtype);path.mkdir();r={'case':kind,'dtype':dtype,'status':'failed','stage':'compile'};start=time.monotonic()
    with (path/'compiler.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
        try:
            import torch,furiosa.torch as ft
            from tplmachine.public_decompositions import inference_decompositions,lower_boolean_casts
            from tplmachine.export import normalize_metadata_assertions
            from tplmachine.edf_export import bind_exported
            model,args=fixture(kind,dtype);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False)
            ep=torch.export.export(model,args,strict=False).run_decompositions(inference_decompositions());normalize_metadata_assertions(ep);bindings=bind_exported(ep,args)
            lower_boolean_casts(ep);bindings=bind_exported(ep,args)
            (path/'operators.json').write_text(json.dumps([{'name':n.name,'op':str(n.target),'shape':str(n.meta.get('val',''))[:160]} for n in ep.graph.nodes if n.op=='call_function']))
            program=ft.compiler.compile(ep,ft.config.CompilerConfig(implicit_type_casting=False,implicit_type_casting_all_activation=False))
            (path/'model.runnable').write_bytes(bytes(program.serialize()))
            with torch.inference_mode():
                ref=(torch.nn.functional.conv2d(args[0],model.weight,model.bias,stride=model.stride,padding=model.padding)
                     if kind=='spatial_real' else torch.nn.functional.max_pool2d(args[0],3,2,1)
                     if kind=='max_pool_values' else model(*args))
            torch.save({'inputs':bindings.runtime_args,'reference':ref},path/'fixture.pt');r['status']='compiled'
        except BaseException as exc:
            traceback.print_exc();message=str(exc);r['error']=type(exc).__name__+': '+message[:800]+' ... '+message[-700:]
    r['compile_s']=time.monotonic()-start;(path/'result.json').write_text(json.dumps(r,indent=2));return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--families',nargs='+');a=p.parse_args();root=Path(a.out);root.mkdir(exist_ok=False,parents=True)
    cases=[(kind,dtype) for kind in a.families for dtype in ('float32','bfloat16')] if a.families else CASES
    import multiprocessing
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        rows=list(pool.map(compile_case,cases,[str(root)]*len(cases)))
    import torch,furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False);torch.set_num_threads(2)
    for r in rows:
        if r['status']!='compiled':continue
        path=root/(r['case']+'-'+r['dtype'])
        try:
            fixture_data=torch.load(path/'fixture.pt',weights_only=True);args=tuple(x.to('furiosa:0') for x in fixture_data['inputs'])
            with torch.inference_mode(),Profiler(str(path/'trace.json')):
                run=ft.Runnable(ft.ir.Runnable.deserialize((path/'model.runnable').read_bytes())).to('furiosa:0');y=run(*args)[0].cpu()
            ref=fixture_data['reference'];r['max_abs']=float((y.float()-ref.float()).abs().max());r['numerical_passed']=bool(torch.allclose(y,ref,atol=.02,rtol=.02))
            events=json.loads((path/'trace.json').read_text())['traceEvents'];r['npu_tasks']=sum('::Task' in e.get('name','') for e in events);r['cpu_routes']=sum('run_by_cpu' in e.get('name','') for e in events)
            r['status']='passed' if r['numerical_passed'] and r['npu_tasks'] and not r['cpu_routes'] else 'gate_failed';del run,args,y
        except BaseException as exc:r.update(stage='npu',status='failed',error=type(exc).__name__+': '+str(exc)[:500])
        (path/'result.json').write_text(json.dumps(r,indent=2))
    (root/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows),flush=True)
if __name__=='__main__':main()
