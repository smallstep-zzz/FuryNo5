"""Bounded CPU preparation windows and single-owner NPU windows, all event driven."""
import concurrent.futures as cf
import contextlib,fcntl,gc,json,os,signal,subprocess,sys,time
from pathlib import Path
from dataclasses import asdict
from collections import deque,Counter
from ..io import read_json,write_json,digest,InputError,file_digest
from .backend import compile_job,scope
from .rules import propose
from .features import extract
from .jobs import wait_process
from .watchdog import cpu_budget,memory_budget,compile_isolated,device_batch


def candidate_jobs(workload,root,limit,version=None,selected_plans=None,estimates=None,search='legacy'):
 if search not in ('legacy','mlp_egraph'):raise InputError('unknown candidate search')
 plans=propose(workload['contract']);features=[extract(workload['contract'],p) for p in plans]
 from .collection_policy import select_plans
 selected,selection=select_plans(plans,limit,workload['query_id'])
 if search=='mlp_egraph':
  from .mlp_egraph import propose as egraph_propose
  plans,report=egraph_propose(workload['contract'],limit=limit)
  selected=list(range(len(plans)))
  selection={'version':'bounded-mlp-egraph-v1','reason':'opt-in structural extraction; not measured promotion','egraph':report,
    'space':[{'index':i,'plan':asdict(p),'selected':True} for i,p in enumerate(plans)]}
 if estimates is not None:
  if selected_plans is not None:raise InputError('choose reproduction plans or estimate shortlist, not both')
  from .tuning import shortlist
  selected,selection=shortlist(plans,limit,estimates,version)
 if selected_plans is not None:
  selected=[i for i,p in enumerate(plans) if asdict(p) in selected_plans]
  if not selected or any(p not in [asdict(v) for v in plans] for p in selected_plans):raise InputError('reproduction plan is not in the typed candidate space')
  selection.update(reason='explicit retained failure reproduction; no latency-based selection',selected_indices=selected)
  for row in selection['space']:row['selected']=row['index'] in selected
 selection_path=Path(root)/'candidate_spaces'/(workload['query_id']+'.json');write_json(selection_path,selection)
 result=[]
 for index in selected:
  plan=asdict(plans[index]);key=digest({'query':workload['query_id'],'fixture':workload['fixture_sha256'],'plan':plan,'source_version':version or file_digest(Path(__file__).with_name('rules.py'))})[:24]
  result.append({'candidate_id':key,'plan':plan,'workload':workload,'output':str(Path(root)/'prepared'/key),'threads':24})
 return result


def fair_model_order(jobs):
 groups={}
 for job in jobs:groups.setdefault(job.get('workload',{}).get('model','default'),deque()).append(job)
 result=[]
 while groups:
  for model in list(groups):
   result.append(groups[model].popleft())
   if not groups[model]:del groups[model]
 return result


def run_queries(workloads,root,config,*,pool=None,stop=None,phase='pilot'):
 if config.get('mode','improvement')!='improvement':raise InputError('candidate compilation/measurement is improvement-only; serving uses load_plan')
 root=Path(root);root.mkdir(parents=True,exist_ok=True);jobs=[];failures=[];completed=[]
 expected=scope(config.get('measurement_policy',{}).get('protocol_version'));write_json(root/'expected_environment.json',expected)
 import resource
 resource.setrlimit(resource.RLIMIT_CORE,(0,0))
 resources=cpu_budget();memory=memory_budget()
 if memory['available_bytes'] is None:raise InputError('cannot establish host/container memory budget')
 memory_workers=(memory['available_bytes']-memory['reserve_bytes'])//memory['per_compile_worker_bytes']
 if memory_workers<1:raise InputError('insufficient effective memory for one compile worker plus reserve')
 resources['compile_workers']=min(resources['compile_workers'],memory_workers);resources['memory']=memory
 write_json(root/'resource_budget.json',resources)
 model_roots=config.get('model_roots',{})
 if model_roots and config.get('device_batch_jobs',1)!=1:raise InputError('shared model queue requires one NPU artifact at a time')
 for w in workloads:
  destination=Path(model_roots.get(w.get('model'),root))
  destination.mkdir(parents=True,exist_ok=True)
  write_json(destination/'expected_environment.json',expected)
  jobs.extend(candidate_jobs(w,destination,config.get('candidates_per_query',4),digest(expected),config.get('candidate_plans',{}).get(w['query_id']),config.get('candidate_estimates',{}).get(w['query_id']),config.get('candidate_search','legacy')))
 jobs=fair_model_order(jobs)

 pending=[]
 for job in jobs:
  path=Path(job['output'])/'measurement.json'
  if path.exists():
   from ..evidence import admit,candidate_rejection
   old=read_json(path)
   admission=admit(old,expected)
   if admission['accepted']:completed.append(old);continue
   if candidate_rejection(old,admission):
    record={'model':job.get('workload',{}).get('model'),'candidate_id':job['candidate_id'],'stage':'retained_evidence_admission','status':'rejected','reasons':admission['reasons'],'measurement':str(path),'training_eligible':False,'action':'preserve and skip candidate'}
    write_json(path.parent/'failure.json',record);failures.append(record);continue
   raise InputError('retained evidence invalid; use a new source/version campaign, not overwrite')
  failure=Path(job['output'])/'failure.json'
  if failure.exists() and not config.get('retry_failed',False):
   record=read_json(failure);record.setdefault('model',job.get('workload',{}).get('model'));failures.append(record);continue
  job.update(threads=resources['compile_threads'],torch_threads=resources['torch_threads']);pending.append(job)
 own=pool is None
 if own:
  # Threads only supervise independent compiler processes; Python work is not GIL-bound here.
  pool=cf.ThreadPoolExecutor(max_workers=resources['compile_workers'])
 started=time.monotonic();batch_index=0;device_state={'consecutive_faults':0}
 try:
  while pending:
   if stop and stop():break
   if len(completed)>=config.get('max_measurements',5000):break
   if time.monotonic()-started>config.get('window_budget_s',900):break
   import shutil
   from .storage import admit as storage_admit
   storage=storage_admit(root,config.get('prepared_queue_bytes',512*1024**2));write_json(root/'storage_budget.json',storage)
   current_memory=memory_budget()
   if current_memory['available_bytes'] is None:raise InputError('cannot establish current memory budget')
   allowed=(current_memory['available_bytes']-current_memory['reserve_bytes'])//current_memory['per_compile_worker_bytes']
   if allowed<1:raise InputError('effective memory budget exhausted; preserve checkpoint and stop')
   if allowed<resources['compile_workers']:
    if not own:raise InputError('external compiler pool exceeds reduced memory budget')
    pool.shutdown(wait=True,cancel_futures=True)
    resources['compile_workers']=int(allowed);pool=cf.ThreadPoolExecutor(max_workers=int(allowed))
   resources['memory']=current_memory
   write_json(root/'resource_budget.json',resources)
   for destination in model_roots.values():write_json(Path(destination)/'resource_budget.json',resources)
   if shutil.disk_usage(root).free<1024**3:raise InputError('disk reserve below 1 GiB; preserving checkpoint and stopping')
   batch=pending[:min(config.get('prepared_queue_jobs',4),config.get('max_measurements',5000)-len(completed))];pending=pending[len(batch):];prepared=[]
   for job in batch:
    if config.get('deadline_unix'):job['compile_timeout_s']=max(1,min(3600,config['deadline_unix']-time.time()-30))
    write_json(Path(job['output'])/'job.json',job)
   write_json(root/'progress.json',{'phase':phase,'queue_state':'CPU_compile','running_candidates':[j['candidate_id'] for j in batch],'models_in_window':dict(Counter(j.get('workload',{}).get('model','default') for j in batch)),'compile_process_limit':resources['compile_workers'],'candidate_list_scope':'submitted window, not simultaneous processes','completed_candidates':len(completed),'failures':len(failures),'remaining_candidates':len(pending),'resource_budget':resources})
   compile_window_id=str(time.time_ns());compile_start=time.monotonic();futures={pool.submit(compile_isolated,j):j for j in batch}
   for future in cf.as_completed(futures):
    job=futures[future]
    try:prepared.append(future.result())
    except Exception as exc:
     record={'model':job['workload'].get('model'),'candidate_id':job['candidate_id'],'query_id':job['workload']['query_id'],'stage':'compile_or_CPU_oracle','family':job['workload']['contract']['family'],'plan':job['plan'],
             'reproduce':[sys.executable,'-m','tplmachine.research.backend','prepare',str(Path(job['output'])/'job.json')],'error':type(exc).__name__,'message':str(exc)[:2500]+'\n...\n'+str(exc)[-2500:]}
     failures.append(record);write_json(Path(job['output'])/'failure.json',record)
   # No compiler work remains submitted/running before the device performance window.
   compile_s=time.monotonic()-compile_start
   import re
   smi_cpu=subprocess.check_output(['furiosa-smi','ps'],text=True)
   if any(re.search(r'\b'+str(m['compile_pid'])+r'\b',smi_cpu) for m in prepared):raise InputError('CPU compile probe unexpectedly owns NPU; do not run it without a device lease')
   ready_bytes=sum(m.get('features',{}).get('artifact_bytes',(Path(m['output'])/'candidate.runnable').stat().st_size) for m in prepared)
   if ready_bytes>config.get('prepared_queue_bytes',512*1024**2):raise InputError('prepared artifact byte budget exceeded')
   # Deduplicate only when both exact serialized code and value/layout bindings match.
   unique={};dedup=[]
   for meta in prepared:
    key=(meta['artifact_sha256'],meta.get('runtime_binding_sha256',meta['input_binding_sha256']),meta.get('workload',{}).get('model') if model_roots else None)
    if key in unique:
     dedup.append({'candidate_id':meta['candidate_id'],'same_as':unique[key]['candidate_id'],'reason':'identical artifact and exact input/output bindings'})
    else:unique[key]=meta
   prepared=list(unique.values())
   # Compile a larger disk-backed window, but bound simultaneous NPU residency.
   all_prepared=prepared
   for device_offset in range(0,len(all_prepared),config.get('device_batch_jobs',1)):
    if stop and stop():
     unmeasured={m['output'] for m in all_prepared[device_offset:]}
     pending=[j for j in jobs if j['output'] in unmeasured]+pending
     break
    prepared=all_prepared[device_offset:device_offset+config.get('device_batch_jobs',1)]
    path=root/'batches'/f'{phase}-{time.time_ns()}.json';write_json(path,{'artifacts':prepared,'expected_environment':expected,'measurement_policy':config.get('measurement_policy')})
    from fxbex.settings import lock_path
    lock=lock_path();lock.parent.mkdir(parents=True,exist_ok=True);wait_start=time.monotonic()
    with contextlib.ExitStack() as window:
     fd=window.enter_context(lock.open('a'))
     fcntl.flock(fd,fcntl.LOCK_EX);lease_wait_s=time.monotonic()-wait_start
     from .isolation import pause_background
     isolation=window.enter_context(pause_background(config.get('pause_job')))
     write_json(root/'progress.json',{'phase':phase,'queue_state':'NPU_execute','active_model':prepared[0].get('workload',{}).get('model'),'request':str(path),'completed_candidates':len(completed),'failures':len(failures),'remaining_candidates':len(pending)})
     device_config=dict(config)
     if config.get('deadline_unix'):device_config['device_hard_timeout_s']=max(1,min(600,config['deadline_unix']-time.time()-30))
     result=device_batch(path,fd,device_config,state=device_state)
    for record in result['records']:
     record.setdefault('model',prepared[0].get('workload',{}).get('model'))
     record['worker_exit_confirmed']=True
     if record.get('status')=='measured':
      from ..evidence import admit,candidate_rejection
      check=admit(record,expected)
      if not check['accepted']:
       if not candidate_rejection(record,check):raise InputError('observation evidence rejected: '+str(check['reasons']))
       failure={'model':record.get('model'),'candidate_id':record['candidate_id'],'stage':'observation_admission','status':'rejected','reasons':check['reasons'],'training_eligible':False,'action':'preserve and skip candidate'}
       write_json(Path(prepared[0]['output'])/'failure.json',failure);failures.append(failure);continue
      completed.append(record)
     else:failures.append(record)
    write_json(path.with_suffix('.accounting.json'),{'compile_window_id':compile_window_id,'compile_window_s':compile_s if device_offset==0 else 0,'compile_window_total_s':compile_s,'lease_wait_s':lease_wait_s,'device_window_including_wait_s':time.monotonic()-wait_start,
      'compiled_window_ready_bytes':ready_bytes,'device_batch_jobs':len(prepared),'compiler_tasks_running_during_measurement':0,'learner_tasks_running_during_measurement':0,
      'worker_exit_confirmed':True,'resource_budget':resources,'background_pause':isolation,'duplicate_artifacts':dedup,'isolation':'drained compile window; no trainer admitted'})
   batch_index+=1
   write_json(root/'progress.json',{'phase':phase,'completed_candidates':len(completed),'remaining_candidates':len(pending),'failures':len(failures),
      'batches':batch_index,'elapsed_s':time.monotonic()-started,'llm_calls':0})
 finally:
  if own:pool.shutdown(wait=True,cancel_futures=True)
 write_json(root/(phase+'-result.json'),{'completed':len(completed),'failures':failures,'remaining':len(pending),'wall_s':time.monotonic()-started,'llm_calls':0})
 for model,destination in model_roots.items():
  write_json(Path(destination)/(phase+'-result.json'),{'model':model,'completed':sum(r.get('model')==model for r in completed),'failures':[r for r in failures if r.get('model')==model],'remaining':sum(j.get('workload',{}).get('model')==model for j in pending),'shared_queue':str(root),'wall_s':time.monotonic()-started,'llm_calls':0})
 return completed,failures
