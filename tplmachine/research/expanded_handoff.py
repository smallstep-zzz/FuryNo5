"""Kernel-event handoff from repair replay to bounded, autonomous HF collection."""
import argparse,os,sys,time
from pathlib import Path
from ..io import read_json,write_json
from ..evidence import proof_intact
from .jobs import wait


def functional_coverage(roots):
 found=set()
 for root in roots:
  for p in Path(root).glob('runs/*/prepared/*/measurement.json'):
   r=read_json(p)
   if r.get('status') not in ('measured','unstable'):continue
   if r.get('source')!='hardware' or r.get('expected_environment') is None or r.get('observed_environment')!=r['expected_environment']:continue
   if not (r.get('numerical_passed') is True and r.get('completion_confirmed') is True and r.get('npu_tasks',0)>0 and all(r.get(k)==0 for k in ('cpu_routes','unknown_graphs','compiler_calls')) and proof_intact(r)):continue
   c=read_json(p.parent/'prepare.json')['workload']['contract'];found.add((c['family'],c['inputs'][0]['dtype']))
 return found


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('--repair-job',required=True);p.add_argument('--discovery-job',required=True);p.add_argument('--proof-root',action='append',required=True);a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
 write_json(root/'handoff.json',{'phase':'waiting_for_repair_completion_event','pid':os.getpid(),'time':time.time()})
 discovery=wait(a.discovery_job);repair=wait(a.repair_job)
 required={(f,d) for f in ('gated_mlp','conv_bn_relu') for d in ('float32','bfloat16')};observed=functional_coverage(a.proof_root)
 stops=[root/'STOP.json',Path(os.environ.get('TPL_COLLECTION_STOP_FILE',str(root/'STOP.json')))];stopped=any(s.exists() and read_json(s).get('stop') is True for s in stops)
 manifest=read_json(root/'collection_manifest.json')
 allowed=discovery.get('returncode')==0 and repair.get('returncode')==0 and required<=observed and bool(manifest['models']) and not stopped
 deadline=time.time()+12*3600
 write_json(root/'handoff.json',{'phase':'authorized' if allowed else 'blocked','functional_coverage':sorted(observed),'stopped':stopped,'repair':repair,'discovery':discovery,'models':len(manifest['models']),'deadline_unix':deadline,'time':time.time(),'unstable_timing_is_not_a_training_label':True,'each_new_candidate_still_requires_full_gates':True})
 if not allowed:return 2
 os.environ.update(TPL_COLLECTION_STOP_FILE=str(root/'STOP.json'),TPL_COMPILER_CACHE=str(root/'dataset/compiler_cache'),TPL_L2_DATASET_ROOT=str(root/'dataset'),HF_HUB_DISABLE_XET='1')
 os.execv(sys.executable,[sys.executable,'-m','tplmachine.research.diverse_collection','run',str(root),'--deadline',str(deadline)])

if __name__=='__main__':raise SystemExit(main())
