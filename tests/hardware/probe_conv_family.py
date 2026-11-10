"""Conv1d layout candidates, independent numerical/trace acceptance per signature."""
import argparse,json,os,time,traceback
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model
os.environ['FXBX_TRACE_STEPS']='1'
class Conv(torch.nn.Module):
 def __init__(self,stride):super().__init__();self.stride=stride
 def forward(self,x,w,b):return torch.nn.functional.conv1d(x,w,b,stride=self.stride,padding=1)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(927);rows=[]
 for c,o,t,s in ((16,16,32,1),(80,384,64,2),(2,3,9,1)):
  root=a.out/f'c{c}_o{o}_t{t}_s{s}';root.mkdir();r={'case':root.name,'status':'failed','tolerance':{'atol':1e-4,'rtol':.01}};start=time.perf_counter()
  try:
   model=Conv(s);args=(torch.randn(1,c,t,dtype=torch.bfloat16),torch.randn(o,c,3,dtype=torch.bfloat16),torch.randn(o,dtype=torch.bfloat16))
   export_model(model,args,root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1);r['compile_and_package_s']=time.perf_counter()-start;maximum=0.
   with GraphFXB(root/'model.fxb') as run,Profiler(str(root/'trace.json')):
    for i in range(5):
     v=tuple(x+i*.03125 for x in args);expected=model(*v);actual,=run.predict(v);maximum=max(maximum,(actual.float()-expected.float()).abs().max().item())
     torch.testing.assert_close(actual,expected,atol=1e-4,rtol=.01)
   events=json.loads((root/'trace.json').read_text())['traceEvents'];tasks=[e for e in events if '::Task::execution_plan::' in e.get('name','')]
   assert tasks;assert not any(e.get('name')=='run_by_cpu' for e in events)
   r.update(status='passed',repeats=5,max_abs_error=maximum,npu_task_events=len(tasks))
  except Exception as e:r['error']=str(e)[-1800:];(root/'failure.txt').write_text(traceback.format_exc())
  r['wall_s']=time.perf_counter()-start;rows.append(r);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
if __name__=='__main__':main()
