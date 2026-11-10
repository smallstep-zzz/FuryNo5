"""Sum/mean axis family: compare CPU and NPU independently for each signature."""
import argparse,json,os,traceback,time
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model
os.environ['FXBX_TRACE_STEPS']='1'
class Reduce(torch.nn.Module):
 def __init__(self,op,dims,keep):super().__init__();self.op=op;self.dims=dims;self.keep=keep
 def forward(self,x):return getattr(torch,self.op)(x,self.dims,keepdim=self.keep)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--axes',choices=['all','row','multi'],default='all');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(2026);rows=[]
 for dtype in (torch.bfloat16,torch.float32):
  for op in ('sum','mean'):
   for dims,keep in (((-1,),True),((0,2),False)):
    if a.axes=='row' and not keep or a.axes=='multi' and keep:continue
    name=str(dtype).split('.')[-1]+'_'+op+'_'+('row' if keep else 'multi');root=a.out/name;root.mkdir();r={'case':name,'status':'failed'};start=time.perf_counter()
    atol,rtol=(1e-5,.008) if dtype==torch.bfloat16 else (2e-6,1e-5);r['tolerance']={'atol':atol,'rtol':rtol}
    try:
     model=Reduce(op,dims,keep);x=torch.randn(2,4,8,dtype=dtype)
     export_model(model,(x,),root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1)
     maximum=0.;nonidentical=0
     with GraphFXB(root/'model.fxb') as run,Profiler(str(root/'trace.json')):
      for i in range(5):
       v=x+i*.03125;expected=model(v);actual,=run.predict((v,));maximum=max(maximum,(actual.float()-expected.float()).abs().max().item());nonidentical+=int((actual!=expected).sum())
       torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
     events=json.loads((root/'trace.json').read_text())['traceEvents'];tasks=[e for e in events if '::Task::execution_plan::' in e.get('name','')]
     assert tasks;assert not any(e.get('name')=='run_by_cpu' for e in events)
     r.update(status='passed',repeats=5,npu_task_events=len(tasks),max_abs_error=maximum,nonidentical=nonidentical)
    except Exception as e:r['error']=str(e)[-1600:];(root/'failure.txt').write_text(traceback.format_exc())
    r['wall_s']=time.perf_counter()-start;rows.append(r);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
if __name__=='__main__':main()
