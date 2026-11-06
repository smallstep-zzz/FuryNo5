"""Bounded CPU preparation windows and single-owner NPU windows, all event driven."""
import concurrent.futures as cf
import contextlib,fcntl,gc,json,os,signal,subprocess,sys,time
from pathlib import Path
from dataclasses import asdict
from ..io import read_json,write_json,digest,InputError,file_digest
from .backend import compile_job,scope
from .rules import propose
from .features import extract
from .jobs import wait_process


def candidate_jobs(workload,root,limit,version=None):
 plans=propose(workload['contract']);features=[extract(workload['contract'],p) for p in plans]
 # Source-space pruning: baseline + diverse nontrivial rule combinations, no target labels.
 selected=list(range(len(plans)))
 if len(selected)>limit:
  selected=[0]+sorted(range(1,len(plans)),key=lambda i:(features[i]['source_op_count']+features[i]['materialize_bytes']/1e6),reverse=True)[:limit-1]
 result=[]
 for index in selected:
  plan=asdict(plans[index]);key=digest({'query':workload['query_id'],'fixture':workload['fixture_sha256'],'plan':plan,'source_version':version or file_digest(Path(__file__).with_name('rules.py'))})[:24]
  result.append({'candidate_id':key,'plan':plan,'workload':workload,'output':str(Path(root)/'prepared'/key),'threads':24})
 return result


def run_queries(workloads,root,config,*,pool=None,stop=None,phase='pilot'):
 root=Path(root);root.mkdir(parents=True,exist_ok=True);jobs=[];failures=[];completed=[]
 expected=scope();write_json(root/'expected_environment.json',expected)
 for w in workloads:jobs.extend(candidate_jobs(w,root,config.get('candidates_per_query',4),digest(expected)))
 pending=[]
 for job in jobs:
  path=Path(job['output'])/'measurement.json'
  if path.exists():
   from ..evidence import admit
   old=read_json(path)
   if admit(old,expected)['accepted']:completed.append(old);continue
   raise InputError('retained evidence invalid; use a new source/version campaign, not overwrite')
  failure=Path(job['output'])/'failure.json'
  if failure.exists() and not config.get('retry_failed',False):
   failures.append(read_json(failure));continue
  pending.append(job)
 own=pool is None
 if own:
  import multiprocessing as mp
  pool=cf.ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn'))
 started=time.monotonic();batch_index=0
 try:
  while pending:
   if stop and stop():break
   if time.monotonic()-started>config.get('window_budget_s',900):break
   import shutil
   if shutil.disk_usage(root).free<1024**3:raise InputError('disk reserve below 1 GiB; preserving checkpoint and stopping')
   batch=pending[:config.get('prepared_queue_jobs',4)];pending=pending[len(batch):];prepared=[]
   for job in batch:write_json(Path(job['output'])/'job.json',job)
   compile_start=time.monotonic();futures={pool.submit(compile_job,j):j for j in batch}
   for future in cf.as_completed(futures):
    job=futures[future]
    try:prepared.append(future.result())
    except Exception as exc:
     record={'candidate_id':job['candidate_id'],'query_id':job['workload']['query_id'],'stage':'compile_or_CPU_oracle','family':job['workload']['contract']['family'],'plan':job['plan'],
             'reproduce':[sys.executable,'-m','tplmachine.research.backend','prepare',str(Path(job['output'])/'job.json')],'error':type(exc).__name__,'message':str(exc)[:2500]+'\n...\n'+str(exc)[-2500:]}
     failures.append(record);write_json(Path(job['output'])/'failure.json',record)
   # No compiler work remains submitted/running before the device performance window.
   compile_s=time.monotonic()-compile_start
   import re
   smi_cpu=subprocess.check_output(['furiosa-smi','ps'],text=True)
   if any(re.search(r'\b'+str(m['compile_pid'])+r'\b',smi_cpu) for m in prepared):raise InputError('CPU compile probe unexpectedly owns NPU; do not run it without a device lease')
   ready_bytes=sum((Path(m['output'])/'candidate.runnable').stat().st_size for m in prepared)
   if ready_bytes>config.get('prepared_queue_bytes',512*1024**2):raise InputError('prepared artifact byte budget exceeded')
   # Deduplicate only when both exact serialized code and value/layout bindings match.
   unique={};dedup=[]
   for meta in prepared:
    key=(meta['artifact_sha256'],meta['input_binding_sha256'])
    if key in unique:
     dedup.append({'candidate_id':meta['candidate_id'],'same_as':unique[key]['candidate_id'],'reason':'identical artifact and exact input/output bindings'})
    else:unique[key]=meta
   prepared=list(unique.values())
   if prepared:
    path=root/'batches'/f'{phase}-{time.time_ns()}.json';write_json(path,{'artifacts':prepared,'expected_environment':expected})
    from fxbex.settings import lock_path
    lock=lock_path();lock.parent.mkdir(parents=True,exist_ok=True);wait_start=time.monotonic()
    with contextlib.ExitStack() as window:
     fd=window.enter_context(lock.open('a'))
     fcntl.flock(fd,fcntl.LOCK_EX)
     from .isolation import pause_background
     isolation=window.enter_context(pause_background(config.get('pause_job')))
     env=dict(os.environ,FXBEX_NPU_LOCK_FD=str(fd.fileno()),FXBEX_NPU_LOCK=str(lock),RAYON_NUM_THREADS='8',OMP_NUM_THREADS='4')
     with path.with_suffix('.log').open('w') as log:
      child=subprocess.Popen([sys.executable,'-m','tplmachine.research.backend',str(path)],env=env,pass_fds=(fd.fileno(),),stdout=log,stderr=subprocess.STDOUT)
      try:code=wait_process(child,config.get('device_hard_timeout_s',600))
      except TimeoutError:
       child.terminate();wait_process(child,60);raise InputError('device worker deadline; stopped without automatic card reset')
     if code in (-11,-6,-7):raise InputError('native device worker fault; campaign stops, no next owner until child exit')
     if code:raise InputError('device worker failed; inspect '+str(path.with_suffix('.log')))
     result=read_json(path.with_suffix('.result.json'))
     smi=subprocess.check_output(['furiosa-smi','ps'],text=True)
     import re
     if re.search(r'\b'+str(child.pid)+r'\b',smi):raise InputError('device worker still mapped after process exit')
    for record in result['records']:
     record['worker_exit_confirmed']=True
     if record.get('status')=='measured':
      from ..evidence import admit
      check=admit(record,expected)
      if not check['accepted']:raise InputError('observation evidence rejected: '+str(check['reasons']))
      completed.append(record)
     else:failures.append(record)
    write_json(path.with_suffix('.accounting.json'),{'compile_window_s':compile_s,'device_window_including_wait_s':time.monotonic()-wait_start,
      'ready_bytes':ready_bytes,'compiler_tasks_running_during_measurement':0,'learner_tasks_running_during_measurement':0,
      'worker_exit_confirmed':True,'background_pause':isolation,'duplicate_artifacts':dedup,'isolation':'drained compile window; no trainer admitted'})
   batch_index+=1
   write_json(root/'progress.json',{'phase':phase,'completed_candidates':len(completed),'remaining_candidates':len(pending),'failures':len(failures),
      'batches':batch_index,'elapsed_s':time.monotonic()-started,'llm_calls':0})
 finally:
  if own:pool.shutdown(wait=True,cancel_futures=True)
 write_json(root/(phase+'-result.json'),{'completed':len(completed),'failures':failures,'remaining':len(pending),'wall_s':time.monotonic()-started,'llm_calls':0})
 return completed,failures
