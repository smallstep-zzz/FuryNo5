"""Int64 index layout must retain high bits, not silently use FP32 arithmetic."""
import argparse,json,os,traceback
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model
os.environ['FXBX_TRACE_STEPS']='1'
class Slice(torch.nn.Module):
    def forward(self,x):return x[:,:16]
class View(torch.nn.Module):
    def forward(self,x):return x.reshape(2,8).transpose(0,1).contiguous()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 rows=[]
 for model,shape in ((Slice(),(1,512)),(View(),(16,))):
  row={'case':type(model).__name__,'status':'failed'};root=a.out/row['case'];root.mkdir()
  try:
   x=(torch.arange(torch.tensor(shape).prod().item(),dtype=torch.int64)+2**60).reshape(shape)
   r=export_model(model,(x,),root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1)
   with GraphFXB(root/'model.fxb') as runtime,Profiler(str(root/'trace.json')):
    for n in range(5):
     actual,=runtime.predict((x+n,));torch.testing.assert_close(actual,model(x+n),atol=0,rtol=0)
   events=json.loads((root/'trace.json').read_text())['traceEvents'];tasks=[e for e in events if '::Task::execution_plan::' in e.get('name','')]
   assert tasks;assert not any(e.get('name')=='run_by_cpu' for e in events)
   row.update(status='passed',repeats=5,exact_i64_high_bits=True,npu_tasks=len(tasks))
  except Exception as e:row['error']=str(e)[-1500:];(root/'failure.txt').write_text(traceback.format_exc())
  rows.append(row);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
if __name__=='__main__':main()
