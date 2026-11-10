"""Independent reusable math cases: exact basic arithmetic, declared unary tolerance."""
import argparse,json,os,traceback,time
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model
os.environ['FXBX_TRACE_STEPS']='1'
class Math(torch.nn.Module):
 def __init__(self,op):super().__init__();self.op=op
 def forward(self,x):
  if self.op=='scale':return x*1.003
  if self.op=='shift':return x+1e-5
  if self.op=='subtract':return x-0.375
  if self.op=='square':return x.pow(2)
  if self.op=='rsqrt':return torch.rsqrt(x)
  if self.op=='silu':return torch.nn.functional.silu(x)
  if self.op=='sigmoid':return torch.sigmoid(x)
  if self.op=='gelu':return torch.nn.functional.gelu(x,approximate='none')
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--ops',nargs='+',default=['scale','shift','subtract','square','rsqrt','gelu']);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);rows=[]
 for dtype in (torch.bfloat16,torch.float32):
  for op in a.ops:
   name=str(dtype).split('.')[-1]+'_'+op;root=a.out/name;root.mkdir();r={'case':name,'status':'failed'}
   # Predeclared intrinsic tolerance. Basic arithmetic must match exactly.
   atol,rtol=((0.,0.) if op not in ('rsqrt','gelu','silu','sigmoid') else ((.002,.01) if dtype==torch.bfloat16 else (3e-6,3e-5)))
   r['tolerance']={'atol':atol,'rtol':rtol};start=time.perf_counter()
   try:
    x=(torch.logspace(-5,3,64) if op=='rsqrt' else torch.linspace(-6,6,64)).to(dtype).reshape(2,4,8);model=Math(op)
    export_model(model,(x,),root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1)
    r['compile_and_package_s']=time.perf_counter()-start;max_abs=0.;max_bf16_ulp=0
    with GraphFXB(root/'model.fxb') as run,Profiler(str(root/'trace.json')):
     for i in range(5):
      v=x+i*.0001 if op=='rsqrt' else x+i*.03125
      expected=model(v);actual,=run.predict((v,));err=(actual.float()-expected.float()).abs();max_abs=max(max_abs,err.max().item())
      if dtype==torch.bfloat16:
       aa=actual.contiguous().view(torch.int16).int();bb=expected.contiguous().view(torch.int16).int()
       aa=torch.where(aa<0,-32768-aa,aa);bb=torch.where(bb<0,-32768-bb,bb)
       max_bf16_ulp=max(max_bf16_ulp,int((aa-bb).abs().max()))
      torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol,equal_nan=True)
    events=json.loads((root/'trace.json').read_text())['traceEvents'];tasks=[e for e in events if '::Task::execution_plan::' in e.get('name','')]
    assert tasks;assert not any(e.get('name')=='run_by_cpu' for e in events)
    r.update(status='passed',repeats=5,npu_task_events=len(tasks),max_abs_error=max_abs,max_bf16_ulp_error=max_bf16_ulp if dtype==torch.bfloat16 else None)
   except Exception as e:r['error']=str(e)[-1600:];(root/'failure.txt').write_text(traceback.format_exc())
   r['wall_s']=time.perf_counter()-start;rows.append(r);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
if __name__=='__main__':main()
