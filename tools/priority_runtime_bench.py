"""Paired same-artifact benchmark; no validation/synchronization guards removed."""
import argparse,importlib.util,statistics,time,json
from pathlib import Path
from tplmachine.io import read_json,write_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--measurement',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 import torch,furiosa.torch as ft
 from furiosa.torch.profiler import Profiler
 from tplmachine.research.npu_lease import npu_lease
 from tplmachine.research.portfolio_binding import load
 from tplmachine.research.region_race import fixture
 from tplmachine.research.l2_rules import compare
 from tplmachine.evidence import coverage
 spec=importlib.util.spec_from_file_location('tplmachine.research._old_selected',a.baseline);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 out=Path(a.output);out.mkdir(parents=True,exist_ok=False);m=read_json(Path(a.measurement)/'result.json');args,ref=fixture(m['family'],m['shape']);samples={'old':[],'new':[]}
 torch.set_num_threads(1)
 with npu_lease(),torch.inference_mode():
  with Profiler(str(out/'trace.json')):
   new=load(a.measurement);resident=tuple(v.to('furiosa:0') for v in args)
   old=module.SelectedRuntime(new.meta,new.binding,list(new.programs),new.specs,new.device,new.sync)
   gates={}
   for name,runtime in (('old',old),('new',new)):
    for _ in range(20):y=runtime(*resident)
    gates[name]=compare(y,ref,{'atol':.02,'rtol':.02})
  events=read_json(out/'trace.json')['traceEvents'];cov=coverage(events,1);cpu=sum(any(k in e.get('name','').lower() for k in ('run_by_cpu','cpu_fallback','run_on_cpu')) for e in events)
  for block in range(30):
   for name,runtime in ([('old',old),('new',new)] if block%2==0 else [('new',new),('old',old)]):
    start=time.monotonic_ns()
    for _ in range(128):runtime(*resident)
    samples[name].append((time.monotonic_ns()-start)/128)
  old.close();new.close()
 from tplmachine.research.adaptive_race import _interval
 ratios=_interval(list(zip(samples['old'],samples['new'])))
 r={'status':'passed' if all(g['passed'] for g in gates.values()) and not cov['unknown_graphs'] and not cpu else 'failed','family':m['family'],'shape':m['shape'],'mean_ns':{n:statistics.fmean(s) for n,s in samples.items()},'ratio_interval_heuristic':ratios,'coverage':cov,'cpu_routes':cpu,'numerical':gates,'samples_ns':samples,'scope':'same resident artifact, complete guarded calls, alternating order; not whole-model throughput'}
 write_json(out/'result.json',r);print(json.dumps(r['mean_ns']))
if __name__=='__main__':main()
