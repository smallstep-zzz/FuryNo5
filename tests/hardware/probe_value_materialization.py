"""Closed layout materialization -> contraction; no CPU fallback acceptance."""
import argparse,json,os,time,traceback
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model
from tplmachine.evidence import execution_plan_coverage
os.environ['FXBX_TRACE_STEPS']='1'
class Model(torch.nn.Module):
 def __init__(self,case):super().__init__();self.case=case
 def forward(self,x,w):
  if self.case=='t_mm':return x.t()@w
  if self.case=='transpose_mm':return x.transpose(0,1)@w
  if self.case=='transpose_bmm':return x.transpose(1,2).bmm(w)
  if self.case=='expand_bmm':return x.expand(2,4,8).bmm(w)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(2);torch.manual_seed(127);rows=[]
 shapes={'t_mm':((8,4),(8,6)),'transpose_mm':((8,4),(8,6)),
         'transpose_bmm':((2,8,4),(2,8,6)),'expand_bmm':((1,4,8),(2,8,6))}
 for case,ss in shapes.items():
  root=a.out/case;root.mkdir();r={'case':case,'status':'failed','tolerance':{'atol':.002,'rtol':.01},'shapes':ss,'dtype':'bfloat16'};started=time.perf_counter()
  try:
   model=Model(case);args=tuple(torch.randn(s,dtype=torch.bfloat16) for s in ss)
   built=export_model(model,args,root/'model.fxb',artifact_root=root/'artifacts',compile_workers=2)
   r['compile_and_package_s']=time.perf_counter()-started;maximum=0.;times=[]
   with GraphFXB(root/'model.fxb') as run,Profiler(str(root/'trace.json')):
    for i in range(5):
     values=tuple(v+i*.0625 for v in args);expected=model(*values);begin=time.perf_counter();actual,=run.predict(values);times.append(time.perf_counter()-begin)
     maximum=max(maximum,(actual.float()-expected.float()).abs().max().item());torch.testing.assert_close(actual,expected,atol=.002,rtol=.01)
   events=json.loads((root/'trace.json').read_text())['traceEvents'];cov=execution_plan_coverage(json.loads(Path(built['plan']).read_text()),events)
   assert cov['expected_compute_graphs']>=2 and cov['unknown_graphs']==0
   cpu=sum(e.get('name')=='run_by_cpu' for e in events);assert cpu==0
   r.update(status='passed',coverage=cov,cpu_routes=cpu,repeats=5,max_abs_error=maximum,profiled_call_s=times)
  except Exception as e:r['error']=str(e)[-1400:];(root/'failure.txt').write_text(traceback.format_exc())
  r['wall_s']=time.perf_counter()-started;rows.append(r);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(r),flush=True)
 raise SystemExit(0 if all(r['status']=='passed' for r in rows) else 1)
if __name__=='__main__':main()
