"""Fresh-process near-tie checks using identical executable/bindings, never new workload counts."""
import contextlib,fcntl,os,time,shutil
from pathlib import Path
from collections import defaultdict
from ..io import read_json,write_json,InputError,digest
from .collection_cache import append
from .watchdog import device_batch
from .storage import admit


def recheck(root,model,accepted,config,stop):
 from fxbex.settings import lock_path
 root=Path(root);groups=defaultdict(list)
 for row in accepted:groups[(row['query_id'],row['input_binding_sha256'])].append(row)
 checked_queries=0
 for (q,binding),rows in groups.items():
  if len(rows)<2 or max(r['duration_ns'] for r in rows)>min(r['duration_ns'] for r in rows)*1.05:continue
  if checked_queries>=2:
   append(root/'reports/session_index.jsonl',{'model':model,'query_id':q,'status':'recheck_deferred','reason':'bounded budget: at most two near-tie queries per model'});continue
  checked_queries+=1
  for session in (2,3):
   if stop() or (config.get('deadline_unix') is not None and time.time()>=config['deadline_unix']-120):return
   destination=root/'dataset/rechecks'/model/digest([q,binding])/f'session-{session}'
   if (destination/'result.json').exists():continue
   admit(root,128*1024**2);metas=[]
   for row in rows:
    original=Path(row['source_path']).parent;out=destination/row['candidate_id'];out.mkdir(parents=True,exist_ok=True)
    original_meta=read_json(original/'prepare.json')
    for name in set(['candidate.runnable','graph.json','source_graph.py','compiler_input_graph.py',*original_meta.get('artifact_files',{}),*original_meta.get('source_files',[])]):
     target=out/name
     if not target.exists():os.link(original/name,target)
    from .bulk_paths import replay_directory
    replay_path=replay_directory(out)
    if not replay_path.exists() or not any(replay_path.iterdir()):shutil.copytree(original/'replay',replay_path,copy_function=os.link,dirs_exist_ok=True)
    (out/'source').mkdir(exist_ok=True)
    meta=read_json(original/'prepare.json');meta.update(output=str(out),primary_observation=str(original/'measurement.json'))
    write_json(out/'prepare.json',meta);write_json(out/'session_metadata.json',{'session':session,'query_id':q,'input_binding_sha256':binding,'candidate_id':row['candidate_id'],'original':str(original/'measurement.json'),'independent_process':True,'same_artifact_and_bindings':True,'reason':'primary difference <=5%; no label used for fitting'})
    metas.append(meta)
   results=[];lock=lock_path();lock.parent.mkdir(parents=True,exist_ok=True)
   with lock.open('a') as fd:
    fcntl.flock(fd,fcntl.LOCK_EX)
    size=config.get('device_batch_jobs',4)
    for index in range(0,len(metas),size):
     request=destination/f'batch-{index//size}.json';write_json(request,{'artifacts':metas[index:index+size],'expected_environment':rows[0]['expected_environment'],'measurement_policy':config['measurement_policy']})
     results.extend(device_batch(request,fd,config)['records'])
   write_json(destination/'result.json',{'session':session,'records':results,'new_independent_workloads':0,'new_candidates':0})
   append(root/'reports/session_index.jsonl',{'model':model,'query_id':q,'input_binding_sha256':binding,'session':session,'candidates':len(rows),'directory':str(destination),'time':time.time()})
