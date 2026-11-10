"""Explicit model BF16/FP32 conversion, no implicit model-wide downcast."""
import argparse,json,os,traceback
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model
os.environ['FXBX_TRACE_STEPS']='1'
class Cast(torch.nn.Module):
 def __init__(self,dtype):super().__init__();self.dtype=dtype
 def forward(self,x):return x.to(self.dtype)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);rows=[]
 for source,target in ((torch.bfloat16,torch.float32),(torch.float32,torch.bfloat16)):
  name=str(source).split('.')[-1]+'_to_'+str(target).split('.')[-1];root=a.out/name;root.mkdir();r={'case':name,'status':'failed'}
  try:
   x=torch.tensor([0.,-0.,1.00390625,-1.00390625,1e-30,1e30,float('inf'),float('nan')],dtype=source);model=Cast(target)
   export_model(model,(x,),root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1)
   with GraphFXB(root/'model.fxb') as run,Profiler(str(root/'trace.json')):
    for i in range(5):
     v=x+i*.03125;actual,=run.predict((v,));torch.testing.assert_close(actual,model(v),atol=0,rtol=0,equal_nan=True)
   events=json.loads((root/'trace.json').read_text())['traceEvents'];tasks=[e for e in events if '::Task::execution_plan::' in e.get('name','')]
   assert tasks;assert not any(e.get('name')=='run_by_cpu' for e in events)
   r.update(status='passed',exact_reference=True,repeats=5,npu_tasks=len(tasks))
  except Exception as e:r['error']=str(e)[-1500:];(root/'failure.txt').write_text(traceback.format_exc())
  rows.append(r);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
if __name__=='__main__':main()
