"""Event-gated detached collection: a failed canary never starts a larger run."""
import argparse, os, sys, time
from pathlib import Path
from ..io import read_json, write_json
from .jobs import wait


def gate(job, canary):
 result=wait(job)
 if result.get('returncode')!=0 or result.get('status')!='completed':
  return False, {'reason':'canary_failed','canary_job':result}
 families=set()
 for path in Path(canary).glob('runs/*/prepared/*/measurement.json'):
  row=read_json(path)
  if row.get('status')=='measured':
   families.add(read_json(path.parent/'prepare.json')['workload']['contract']['family'])
 return families >= {'gated_mlp','conv_bn_relu'}, {'verified_families':sorted(families)}


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('root');p.add_argument('--canary-job',required=True);p.add_argument('--canary-root',required=True)
 p.add_argument('--pack',required=True);p.add_argument('--deadline',required=True,type=float)
 a=p.parse_args();root=Path(a.root);root.mkdir(parents=True,exist_ok=True)
 ok,details=gate(a.canary_job,a.canary_root)
 stop=Path(os.environ.get('TPL_COLLECTION_STOP_FILE',str(root/'STOP.json')))
 stopped=stop.exists() and read_json(stop).get('stop') is True
 ok=ok and not stopped and time.time()<a.deadline-180
 write_json(root/'handoff.json',dict(details,authorized=ok,stopped=stopped,time=time.time(),deadline=a.deadline))
 if not ok:return 2
 os.execv(sys.executable,[sys.executable,'-m','tplmachine.research.l2_collect','run',str(root),'--pack',a.pack,'--deadline',str(a.deadline)])


if __name__=='__main__':raise SystemExit(main())
