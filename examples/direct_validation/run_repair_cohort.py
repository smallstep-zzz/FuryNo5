"""Up to four CPU compilers; all drain before serial NPU admission and timing."""
import argparse,json,os,selectors,signal,subprocess,time
from pathlib import Path

def memory_headroom(cgroup=Path('/sys/fs/cgroup')):
 limit=(cgroup/'memory.max').read_text().strip()
 if limit=='max':return float('inf')
 used=int((cgroup/'memory.current').read_text());stat=dict(line.split() for line in (cgroup/'memory.stat').read_text().splitlines())
 # Clean file cache is reclaimable even on the active LRU; never credit dirty/shared pages.
 clean=max(0,int(stat.get('file',0))-sum(int(stat.get(k,0)) for k in ('shmem','file_dirty','file_writeback','unevictable')))
 reclaimable=clean
 return int(limit)-used+reclaimable

def preparation_budget(models,runs):
 # Compiler planning can exceed model-weight size: learn from retained process peaks.
 peaks={}
 for path in Path(runs).rglob('result.json'):
  try:row=json.loads(path.read_text())
  except (OSError,ValueError):continue
  if isinstance(row,dict) and isinstance(row.get('peak_rss_kib'),(int,float)):
   name=row.get('model');peaks[name]=max(peaks.get(name,0),row['peak_rss_kib']*1024)
 return 8*1024**3+sum(max(12*1024**3,peaks.get(name,0)*1.25) for name in models)

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--models',nargs='+',default=['lfm2','qwen35','deit','resnet18']);p.add_argument('--dtype',default='bfloat16',choices=['bfloat16','float32']);p.add_argument('--after-job');p.add_argument('--partition-size',type=int,default=0);p.add_argument('--spatial-models',nargs='*',default=[]);p.add_argument('--fold-bn-models',nargs='*',default=[]);a=p.parse_args()
 root=Path('/root/TCLMachine_test');out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
 if len(a.models)>4:raise ValueError('at most four compiler workers')
 budget=preparation_budget(a.models,root/'runs')
 if memory_headroom()<budget:raise RuntimeError(f'insufficient cohort memory headroom for {budget/1024**3:.1f} GiB historical-peak budget; use fewer models')
 workers=[];selector=selectors.DefaultSelector();ledger={'phase':'parallel_cpu_prepare','dtype':a.dtype,'workers':[]}
 def save():(out/'ledger.json').write_text(json.dumps(ledger,indent=2))
 def stop(*args):raise KeyboardInterrupt('cohort stopped')
 signal.signal(signal.SIGTERM,stop)
 try:
  for name in a.models:
   ready_r,ready_w=os.pipe();admit_r,admit_w=os.pipe();log=(out/(name+'.log')).open('w')
   command=[str(root/'.venv/bin/python'),'-u',str(root/'run_model.py'),name,'--dtype',a.dtype,'--out',str(out/name),'--ready-fd',str(ready_w),'--admit-fd',str(admit_r)]
   if a.partition_size:command+=['--partition-size',str(a.partition_size)]
   if name in a.spatial_models:command+=['--spatial-conv']
   if name in a.fold_bn_models:command+=['--fold-bn']
   child=subprocess.Popen(command,stdout=log,stderr=log,pass_fds=(ready_w,admit_r),start_new_session=True,env=dict(os.environ,RAYON_NUM_THREADS='8',OMP_NUM_THREADS='4'))
   os.close(ready_w);os.close(admit_r);w={'model':name,'process':child,'admit':admit_w,'log':log,'ready':False};workers.append(w);selector.register(ready_r,selectors.EVENT_READ,w)
   ledger['workers'].append({'model':name,'pid':child.pid});save()
  while selector.get_map():
   events=selector.select(3600)
   if not events:raise TimeoutError('CPU preparation event deadline')
   for key,_ in events:
    key.data['ready']=os.read(key.fd,1)==b'1';selector.unregister(key.fd);os.close(key.fd)
  ledger['phase']='serial_npu_validation';save()
  if a.after_job:
   from tplmachine.research.jobs import wait
   ledger['phase']='waiting_predecessor_npu_job';save();wait(a.after_job)
  # Native services may bypass our lease. Wait for their exit event, never allocate into EBUSY.
  from tplmachine.research.npu_lease import external_owners
  from tplmachine.research.jobs import pidfd_open
  import select
  while True:
   owners=external_owners()
   if not owners:break
   ledger.update(phase='waiting_external_npu_owner',external_pids=owners);save()
   for pid in owners:
    try:fd=pidfd_open(pid)
    except ProcessLookupError:continue
    try:select.select([fd],[],[])
    finally:os.close(fd)
  ledger.update(phase='serial_npu_validation',external_pids=[]);save()
  for w in workers:
   ledger['active_model']=w['model'];save()
   if w['ready']:os.write(w['admit'],b'1')
   os.close(w['admit']);w['admit']=None
   try:code=w['process'].wait(timeout=1800)
   except subprocess.TimeoutExpired:os.killpg(w['process'].pid,signal.SIGKILL);code=w['process'].wait()
   result=out/w['model']/'result.json'
   if not result.exists():
    result.parent.mkdir(exist_ok=True);result.write_text(json.dumps({'model':w['model'],'status':'process_failed','compute_dtype':a.dtype,'phase':'worker_crash','error':f'worker exited {code} before result receipt','npu_execution':'unknown'}))
   ledger.setdefault('results',[]).append({'model':w['model'],'returncode':code});save()
  ledger['phase']='completed';ledger.pop('active_model',None);save()
 finally:
  for w in workers:
   if w['process'].poll() is None:os.killpg(w['process'].pid,signal.SIGTERM);w['process'].wait()
   if w['admit'] is not None:os.close(w['admit'])
   w['log'].close()
  selector.close()
 print(json.dumps(ledger),flush=True)
if __name__=='__main__':main()
