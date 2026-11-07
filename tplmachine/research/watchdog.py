"""Per-test process isolation, kernel completion events, bounded recovery and crash receipts."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from ..io import read_json,write_json,InputError
from .jobs import wait_process


def cpu_budget(available=None):
 if available is None:available=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
 total=max(1,int(available*.90));workers=min(4,max(1,available//2));torch_threads=1
 return {'available_cores':available,'cpu_fraction':.90,'cpu_total':total,'compile_workers':workers,
         'compile_threads':5,'torch_threads':torch_threads}


def memory_budget(*,proc_root='/proc',cgroup_root='/sys/fs/cgroup'):
 available=None;limit=None;used=None;raw=None;host_available=None;clean=0;credit=0;pressure=None
 try:
  info={line.split(':')[0]:int(line.split()[1])*1024 for line in (Path(proc_root)/'meminfo').read_text().splitlines() if line.startswith(('MemTotal:','MemAvailable:'))}
  host_available=info['MemAvailable'];available=host_available;limit=info['MemTotal'];raw=available
  base=Path(cgroup_root);p=base/'memory.max'
  if p.exists() and p.read_text().strip()!='max':
   limit=min(limit,int(p.read_text()));used=int((base/'memory.current').read_text());raw=min(host_available,max(0,limit-used));available=raw
   try:
    stats={k:int(v) for k,v in (line.split() for line in (base/'memory.stat').read_text().splitlines())}
    pressure=max(float(part.split('=',1)[1]) for line in (base/'memory.pressure').read_text().splitlines() for part in line.split() if part.startswith('avg10='))
    # Only half of cold file cache is credited. Never credit anonymous, active,
    # mapped, shared or dirty/writeback memory; keep the original reserve too.
    clean=max(0,stats.get('inactive_file',0)-sum(stats.get(k,0) for k in ('file_dirty','file_writeback','shmem','file_mapped')))
    if pressure<=.5:credit=clean//2
    available=min(host_available,max(0,limit-used)+credit)
   except (OSError,KeyError,ValueError):pass
 except (OSError,KeyError,ValueError):pass
 reserve=max(1024**3,int((limit or 0)*.10))
 return {'effective_limit_bytes':limit,'available_bytes':available,'available_without_reclaim_bytes':raw,'host_available_bytes':host_available,
         'cgroup_used_bytes':used,'clean_inactive_file_bytes':clean,'reclaim_credit_bytes':credit,'reclaim_fraction':.5,
         'memory_pressure_avg10':pressure,'reserve_bytes':reserve,'per_compile_worker_bytes':2*1024**3}


def observe(command,log_path,*,timeout,env=None,pass_fds=()):
 log_path=Path(log_path);log_path.parent.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 with log_path.open('ab',buffering=0) as log:
  child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,pass_fds=pass_fds,start_new_session=True)
  write_json(log_path.with_suffix('.running.json'),{'pid':child.pid,'phase':'process_started','started_unix':time.time(),'timeout_s':timeout,'command':command})
  timed_out=False;cancelled=False;end=time.monotonic()+timeout
  while True:
   try:code=wait_process(child,max(.01,min(300,end-time.monotonic())));break
   except TimeoutError:
    stop_file=(env or os.environ).get('TPL_COLLECTION_STOP_FILE')
    if stop_file and Path(stop_file).exists():
     try:cancelled=read_json(stop_file).get('stop') is True
     except (OSError,ValueError):cancelled=True
    if not cancelled and time.monotonic()<end:continue
    timed_out=not cancelled;os.killpg(child.pid,signal.SIGTERM)
    try:code=wait_process(child,10)
    except TimeoutError:
     os.killpg(child.pid,signal.SIGKILL);code=wait_process(child,10)
    break
 receipt={'pid':child.pid,'returncode':code,'status':'cancelled' if cancelled else ('timeout' if timed_out else ('crashed' if code<0 else ('passed' if code==0 else 'failed'))),
          'signal':signal.Signals(-code).name if code<0 else None,'wall_s':time.monotonic()-start,'log':str(log_path),'command':command,
          'completion':'kernel pidfd','exit_confirmed':True}
 if code:
  with log_path.open('rb') as stream:
   stream.seek(max(0,log_path.stat().st_size-3000));receipt['log_tail']=stream.read().decode(errors='replace')
 write_json(log_path.with_suffix('.exit.json'),receipt);return receipt


def compile_isolated(job):
 root=Path(job['output']);env=dict(os.environ,RAYON_NUM_THREADS=str(job['threads']),OMP_NUM_THREADS=str(job.get('torch_threads',1)),OPENBLAS_NUM_THREADS='1')
 receipt=observe([sys.executable,'-m','tplmachine.research.backend','prepare',str(root/'job.json')],root/'compile.log',timeout=job.get('compile_timeout_s',3600),env=env)
 if receipt['returncode'] or receipt['status']=='timeout':raise InputError(json.dumps(receipt))
 return read_json(root/'prepare.json')


def device_health(pid,allowlist=('npu2',)):
 ps=subprocess.run(['furiosa-smi','ps'],capture_output=True,text=True,timeout=15,check=True).stdout
 import re
 mapped=bool(re.search(r'\b'+str(pid)+r'\b',ps))
 report=json.loads(subprocess.run(['furiosa-smi','status','--format','json'],capture_output=True,text=True,timeout=15,check=True).stdout)
 devices=[]
 def visit(value):
  if isinstance(value,dict):
   if value.get('device') in allowlist:devices.append({'device':value['device'],'liveness':value.get('liveness')})
   for v in value.values():visit(v)
  elif isinstance(value,list):
   for v in value:visit(v)
 visit(report)
 healthy=bool(devices) and all(d['liveness']=='alive' for d in devices) and not mapped
 return {'safe_to_admit_next':healthy,'exited_pid_still_mapped':mapped,'devices':devices,
         'scope':'admission health only; next graph still requires official execution trace'}


def device_batch(path,fd,config,*,depth=0,state=None):
 if config.get('deadline_unix') and time.time()>=config['deadline_unix']-30:raise InputError('campaign deadline reached; no next device admission')
 path=Path(path);request=read_json(path);state=state if state is not None else {'consecutive_faults':0}
 env=dict(os.environ,FXBEX_NPU_LOCK_FD=str(fd.fileno()),FXBEX_NPU_LOCK=str(fd.name),RAYON_NUM_THREADS='8',OMP_NUM_THREADS='4')
 timeout=config.get('device_hard_timeout_s',600)
 if config.get('deadline_unix'):timeout=max(1,min(timeout,config['deadline_unix']-time.time()-20))
 receipt=observe([sys.executable,'-m','tplmachine.research.backend',str(path)],path.with_suffix('.log'),timeout=timeout,env=env,pass_fds=(fd.fileno(),))
 try:health=device_health(receipt['pid'],config.get('device_allowlist',['npu2']))
 except (OSError,ValueError,subprocess.SubprocessError) as exc:health={'safe_to_admit_next':False,'error':str(exc)[:1000]}
 receipt['health']=health
 write_json(path.with_suffix('.exit.json'),receipt)
 if receipt['returncode']==0 and receipt['status']=='passed':
  if not health['safe_to_admit_next']:raise InputError('NPU unhealthy or exited worker still mapped; queue halted: '+str(path))
  result=read_json(path.with_suffix('.result.json'));state['consecutive_faults']=0;return result
 if receipt.get('status')=='cancelled':raise InputError('collection stop requested; no further device admission')
 state['consecutive_faults']+=1
 artifacts=request['artifacts'];event={**receipt,'request':str(path),'candidate_ids':[m['candidate_id'] for m in artifacts],
                                     'attribution':'single candidate' if len(artifacts)==1 else 'batch fault; individual attribution unknown'}
 events=path.parent.parent/'worker_failures.jsonl'
 with events.open('a') as stream:stream.write(json.dumps(event)+'\n');stream.flush();os.fsync(stream.fileno())
 if not health['safe_to_admit_next']:raise InputError('NPU unhealthy or exited worker still mapped; queue halted: '+str(path))
 if state['consecutive_faults']>=config.get('max_consecutive_worker_faults',8):raise InputError('consecutive worker fault circuit breaker; inspect '+str(events))
 if len(artifacts)==1:
  m=artifacts[0];record={'status':receipt['status'],'stage':'NPU_worker','candidate_id':m['candidate_id'],'query_id':m['query_id'],
   'signal':receipt['signal'],'returncode':receipt['returncode'],'reproduce':receipt['command'],'log':receipt['log'],
   'exit_confirmed':True,'health':health,'npu_execution':'unknown; no success claim after fault'}
  write_json(Path(m['output'])/'failure.json',record);return {'records':[record]}
 records=[];mid=len(artifacts)//2
 # Split attribution is bounded by the original queue's maximum batch size.
 for index,part in enumerate((artifacts[:mid],artifacts[mid:])):
  child=path.with_name(path.stem+f'-isolate-{index}.json');write_json(child,{**request,'artifacts':part})
  records.extend(device_batch(child,fd,config,depth=depth+1,state=state)['records'])
 return {'records':records}
