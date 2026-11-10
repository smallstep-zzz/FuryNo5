"""Sequential device acceptance groups; durable jobs owns completion notification."""
import argparse,json,os,subprocess,sys,time,select
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--groups',nargs='+',choices=['elementary','reduction','layernorm','conv'],default=['elementary','reduction','layernorm','conv']);p.add_argument('--elementary-ops',nargs='+');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
 from tplmachine.research.npu_lease import external_owners
 # Official services can bypass our lock; wait for their process-exit event.
 for pid in external_owners():
  (a.out/'progress.json').write_text(json.dumps({'phase':'waiting_external_owner','pid':pid}))
  try:fd=os.pidfd_open(pid)
  except ProcessLookupError:continue
  try:select.select([fd],[],[])
  finally:os.close(fd)
 start=time.monotonic();rows=[]
 scripts={'elementary':'probe_elementary_families.py','reduction':'probe_reduction_family.py','layernorm':'probe_layer_norm_family.py','conv':'probe_conv_family.py'}
 for group in dict.fromkeys(a.groups):
  root=a.out/group;(a.out/'progress.json').write_text(json.dumps({'phase':'acceptance','group':group,'elapsed_s':time.monotonic()-start}))
  command=[sys.executable,str(Path(__file__).with_name(scripts[group])),'--out',str(root)]
  if group=='elementary' and a.elementary_ops:command+=['--ops',*a.elementary_ops]
  with (a.out/(group+'.log')).open('w') as log:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
  result=root/'summary.json'
  if result.exists():rows.extend(dict(v,group=group) for v in json.loads(result.read_text()))
  if r.returncode or not result.exists():rows.append({'group':group,'case':'worker_exit','status':'failed','exit_code':r.returncode})
  summary={'cases':rows,'passed':sum(v['status']=='passed' for v in rows),'total':len(rows),'wall_s':time.monotonic()-start}
  (a.out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='cases'}),flush=True)
 final='passed' if summary['passed']==summary['total'] else 'failed'
 (a.out/'progress.json').write_text(json.dumps({'phase':final,'wall_s':summary['wall_s']}))
 raise SystemExit(0 if final=='passed' else 1)
if __name__=='__main__':main()
