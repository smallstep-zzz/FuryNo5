"""End-to-end shared rule acceptance, distinguishing constants from NPU compute."""
import argparse,json,os,time,traceback
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model
from tplmachine.evidence import execution_plan_coverage
os.environ['FXBX_TRACE_STEPS']='1'
class Rope(torch.nn.Module):
 def forward(self,x,c,s):
  r=c.shape[-1];a=x[...,:r];h=torch.cat((-a[...,r//2:],a[...,:r//2]),-1)
  return torch.cat((a*c.unsqueeze(1)+h*s.unsqueeze(1),x[...,r:]),-1)
class Iota(torch.nn.Module):
 def __init__(self,dtype):super().__init__();self.dtype=dtype
 def forward(self):return torch.arange(16,dtype=self.dtype)
class Slice(torch.nn.Module):
 def forward(self,x):return x[:,:16]
class Transpose(torch.nn.Module):
 def forward(self,x):return x.reshape(2,8).transpose(0,1).contiguous()
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(432)
 cases=[('rope_h'+str(h),Rope(),tuple(torch.randn(s,dtype=torch.bfloat16) for s in ((1,h,8,256),(1,8,64),(1,8,64)))) for h in (4,24)]
 cases += [('iota_'+str(d).split('.')[-1],Iota(d),()) for d in (torch.int32,torch.int64)]
 cases += [('singleton_slice',Slice(),(torch.arange(512,dtype=torch.float32).reshape(1,512),)),('transpose',Transpose(),(torch.arange(16,dtype=torch.float32),))]
 rows=[]
 for name,model,args in cases:
  root=a.out/name;root.mkdir();r={'case':name,'status':'failed'}
  try:
   built=export_model(model,args,root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1)
   with GraphFXB(root/'model.fxb') as run,Profiler(str(root/'trace.json')):
    for i in range(5):
     values=tuple(v+i*.0625 for v in args);actual,=run.predict(values);torch.testing.assert_close(actual,model(*values),atol=0,rtol=0)
   events=json.loads((root/'trace.json').read_text())['traceEvents'];plan=json.loads(Path(built['plan']).read_text());cov=execution_plan_coverage(plan,events)
   assert cov['unknown_graphs']==0;assert not any(e.get('name')=='run_by_cpu' for e in events)
   if cov['static_preparation_steps']:assert all(v['call_observed'] for v in cov['static_preparation_steps'])
   r.update(status='constant_preparation_verified' if not cov['expected_compute_graphs'] else 'passed',coverage=cov,exact_reference=True,repeats=5)
  except Exception as e:r['error']=str(e)[-1400:];(root/'failure.txt').write_text(traceback.format_exc())
  rows.append(r);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
if __name__=='__main__':main()
