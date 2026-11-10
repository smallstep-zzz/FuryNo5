"""Composite LayerNorm must pass original Torch output, not just primitive tests."""
import argparse,json,os,time,traceback
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model
from tplmachine.evidence import execution_plan_coverage
os.environ['FXBX_TRACE_STEPS']='1'
class Norm(torch.nn.Module):
 def __init__(self,shape,eps,transpose=False):super().__init__();self.shape=shape;self.eps=eps;self.transpose=transpose
 def forward(self,x,w,b):
  if self.transpose:x=x.transpose(1,2)
  return torch.nn.functional.layer_norm(x,self.shape,w,b,self.eps)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--strided-only',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(73);rows=[]
 for name,dtype,shape,norm,eps in [('bf16_text',torch.bfloat16,(1,16,384),(384,),1e-12),('fp32_row',torch.float32,(2,4,32),(32,),1e-5),('fp32_multi',torch.float32,(2,4,8),(4,8),1e-5),('fp32_strided',torch.float32,(2,32,4),(32,),1e-5)]:
  if a.strided_only and name!='fp32_strided':continue
  root=a.out/name;root.mkdir();r={'case':name,'status':'failed'};start=time.perf_counter();atol,rtol=(.002,.01) if dtype==torch.bfloat16 else (2e-6,3e-5);r['tolerance']={'atol':atol,'rtol':rtol}
  try:
   model=Norm(norm,eps,transpose=name=='fp32_strided');args=(torch.randn(shape,dtype=dtype),torch.ones(norm,dtype=dtype),torch.zeros(norm,dtype=dtype))
   built=export_model(model,args,root/'model.fxb',artifact_root=root/'artifacts',compile_workers=4);r['compile_and_package_s']=time.perf_counter()-start;maximum=0.
   with GraphFXB(root/'model.fxb') as run,Profiler(str(root/'trace.json')):
    for i in range(5):
     values=tuple(v+i*.03125 for v in args);expected=model(*values);actual,=run.predict(values)
     maximum=max(maximum,(actual.float()-expected.float()).abs().max().item());torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol)
   events=json.loads((root/'trace.json').read_text())['traceEvents'];cov=execution_plan_coverage(json.loads(Path(built['plan']).read_text()),events)
   assert cov['unknown_graphs']==0 and cov['expected_compute_graphs']>0;assert not any(e.get('name')=='run_by_cpu' for e in events)
   r.update(status='passed',repeats=5,max_abs_error=maximum,coverage=cov)
  except Exception as e:r['error']=str(e)[-1800:];(root/'failure.txt').write_text(traceback.format_exc())
  r['wall_s']=time.perf_counter()-start;rows.append(r);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
if __name__=='__main__':main()
