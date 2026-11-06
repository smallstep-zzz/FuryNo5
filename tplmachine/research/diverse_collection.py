"""Bounded collection-only model rotation; no predictor fitting, promotion or publishing."""
import argparse,os,time,sys,json,shutil,signal,subprocess,collections
from pathlib import Path
from ..io import read_json,write_json,digest,file_digest,InputError
from .collection_policy import POLICY,StopControl
from .collection_cache import ModelCache,append
from .model_rotation import freeze,extract
from .jobs import launch,wait
from .watchdog import observe,cpu_budget,memory_budget
from .pipeline import run_queries
from .fixtures import load_fixture
from .storage import admit,usage


def quality_report(root):
 root=Path(root);measurements=[];failures=[];fixtures=[]
 for p in (root/'dataset').glob('models/*/fixtures.json'):fixtures.extend(read_json(p))
 for p in (root/'dataset').glob('measurements/*/prepared/*/measurement.json'):measurements.append(read_json(p))
 for p in (root/'dataset').glob('measurements/*/prepared/*/failure.json'):failures.append(read_json(p))
 rechecks=[read_json(p) for p in (root/'dataset/rechecks').glob('*/*/session-*/*/measurement.json')]
 accepted=[r for r in measurements if r['status']=='measured'];by={}
 for r in accepted:by.setdefault((r['query_id'],r['input_binding_sha256']),[]).append(r)
 comparable={q:rs for q,rs in by.items() if len(rs)>1}
 meaningful=sum(max(r['duration_ns'] for r in rs)>min(r['duration_ns'] for r in rs)*1.05 for rs in comparable.values())
 def counts(key):return dict(collections.Counter(key(r) for r in fixtures))
 coverage={'selected_contracts':len({r['query_id'] for r in fixtures}),'measured_contracts':len({r['query_id'] for r in accepted}),'measured_input_instances':len(by),'comparison_policy':'same canonical contract AND exact input/constant bindings','successful_candidates':len(accepted),
 'comparable_queries':len(comparable),'queries_with_over_5_percent_observed_range':meaningful,'range_is_not_significance_test':True,
 'measured_models':dict(collections.Counter(r['model'] for r in accepted)),'measured_family_codes':dict(collections.Counter(str(r['features']['family_code']) for r in accepted)),'measured_dtype_codes':dict(collections.Counter(str(r['features'].get('input_dtype_code','unknown')) for r in accepted)),
 'measured_state_support':'stateless primitives; cache/state transitions remain measurement_missing','coverage_scope':'models/structures/families below count selected fixtures; measured_* fields count accepted NPU records',
 'models':counts(lambda r:r['model']),'structures':counts(lambda r:r['structure']),'families':counts(lambda r:r['contract']['family']),
 'dtypes':counts(lambda r:r['contract']['inputs'][0]['dtype']),'stages':counts(lambda r:r['source']['stage']),
 'depth':counts(lambda r:str(r['source']['depth_bucket'])),'layout':counts(lambda r:str(r['contract']['inputs'][0]['stride'])),
 'state':counts(lambda r:r['contract']['state']),'split':counts(lambda r:r['split']),'training_performed':False,'test_labels_opened':False}
 timing={'protocol':POLICY,'accepted':len(accepted),'raw_records':len(measurements),'failed_candidates':len(failures),
 'status_counts':dict(collections.Counter(r['status'] for r in measurements)),'main_execution_count':sum(r.get('execution_count',0) for r in measurements),
 'independent_recheck_sessions':sum(1 for p in (root/'dataset/rechecks').glob('*/*/session-*/result.json')),
 'repeat_calls_separate_from_independent_workloads':True,
 'block_counts':dict(collections.Counter(str(len(r.get('blocks',[]))) for r in measurements)),
 'timer_limited':sum(r.get('timer_limited',False) for r in measurements),'raw_block_values_retained':True,'recheck_execution_count':sum(r.get('execution_count',0) for r in rechecks),'all_execution_count':sum(r.get('execution_count',0) for r in measurements+rechecks),'confidence_guarantee':False}
 account={'compile_s':sum(read_json(p).get('compiler_call_s',0) for p in (root/'dataset').glob('measurements/*/prepared/*/prepare.json')),
 'load_s':sum(r.get('load_s',0) for r in measurements),'h2d_s':sum(r.get('h2d_s',0) for r in measurements),
 'd2h_s':sum(r.get('d2h_s',0) for r in measurements),'unprofiled_timing_s':sum(r.get('timing_sample_s',0) for r in measurements),
 'device_wait_s':sum(read_json(p).get('lease_wait_s',0) for p in (root/'dataset').glob('measurements/*/batches/*.accounting.json')),'cleanup_time_s':sum(json.loads(line).get('wall_s',0) for line in (root/'reports/cache_cleanup.jsonl').read_text().splitlines()) if (root/'reports/cache_cleanup.jsonl').exists() else None,'wait_cleanup_note':'known durations summed; legacy ledger rows without timing remain unknown and are not inferred',
 'physical_npu_busy_time':'unknown; timing is host completion latency, not task occupancy','storage':usage(root),'cpu':cpu_budget(),'memory':memory_budget()}
 parent_family=lambda value:'decoder_or_encoder_decoder' if value in ('decoder','encoder_decoder') else value
 structure_by_model={r['model']:r['structure'] for r in fixtures}
 measured_families=collections.Counter(parent_family(structure_by_model[r['model']]) for r in accepted)
 coverage['measured_structure_families']=dict(measured_families)
 coverage['split_structure_families']={split:dict(collections.Counter(parent_family(structure_by_model[r['model']]) for r in accepted if r['split']==split)) for split in ('train','validation','reuse_only')}
 manifest_path=root/'collection_manifest.json'
 if manifest_path.exists():
  planned=[m for m in read_json(manifest_path)['models'] if m['split']!='final_test']
  coverage['planned_models_without_NPU_measurements']=[m['repo'] for m in planned if m['repo'] not in coverage['measured_models']]
  coverage['unmeasured_structure_families']=sorted({parent_family(m['structure']) for m in planned}-set(measured_families))
 coverage['statistical_significance']='not established; observed ranges and raw noise diagnostics only'
 for name,value in [('coverage_report',coverage),('timing_quality_report',timing),('resource_accounting',account)]:write_json(root/'reports'/(name+'.json'),value)
 (root/'reports/coverage_report.md').write_text(f"# Collection coverage\n\nMeasured contracts: {coverage['measured_contracts']}; successful candidates: {len(accepted)}; comparable queries: {len(comparable)}.\n\nStructures: {coverage['structures']}\n\nNo predictor training or final-test labels. Full-model/state support is not established.\n")
 (root/'reports/timing_quality_report.md').write_text(f"# Timing quality\n\n{timing['status_counts']}\n\nMain executions: {timing['main_execution_count']}; these are repeats, not independent contracts.\n\nBlock means, not per-call percentiles. Operational error/drift estimates have no guaranteed confidence coverage.\n")
 write_json(root/'dataset/dataset_index.json',{'schema':'collection-only.v1','workloads':fixtures,'measurements':[{'query_id':r['query_id'],'candidate_id':r['candidate_id'],'status':r['status'],'source_path':r['source_path'],'protocol':r.get('measurement_protocol_version')} for r in measurements],
 'failure_count':len(failures),'field_roles':{'precompile_X':'source numeric features and graph, excluding artifact_bytes','postcompile_metadata':['artifact_bytes'],'measured_y':['duration_mean_ns','blocks','timing_statistics'],'provenance_only':['model','revision','license'],'observed_task_counts':'measurement evidence only, never precompile X'},'fit_predictors':False,'label_X_separate':True})
 return coverage,timing


def collect(root,deadline,canary_job=None):
 deadline=min(deadline,time.time()+12*3600)
 root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True);root.chmod(0o700)
 import fcntl
 campaign_lock=(root/'campaign.lock').open('a');fcntl.flock(campaign_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (root/'result.json').exists():
  history=root/'reports/previous_results';history.mkdir(parents=True,exist_ok=True);shutil.move(str(root/'result.json'),str(history/(str(time.time_ns())+'.json')))
 stop=StopControl(root);cache=ModelCache(root)
 write_json(root/'reports/launch_environment.json',{'time':time.time(),'host_affinity':sorted(os.sched_getaffinity(0)),'cpu_budget':cpu_budget(),'memory_budget':memory_budget(),'background_jobs':'unknown outside owned campaign','device_allowlist':['npu2'],'driver_version':'unknown unless supplied by official device metadata'})
 write_json(root/'measurement_policy.json',POLICY);write_json(root/'authorization.json',{'new_campaign':True,'max_data_bytes':100_000_000_000,'deadline_unix':deadline,'stop_check_s':300,'no_training':True,'no_publish':True})
 if canary_job:
  receipt=wait(canary_job)
  if receipt['status']!='completed':raise InputError('new protocol NPU canary failed; no broad collection')
 cache.preflight();manifest=freeze(root);completed=[];primary_limit=min(20000,max(1,int(manifest.get('primary_measurement_limit',5000))))
 for name in ('failure_index','duplicate_index','session_index'):(root/'reports'/(name+'.jsonl')).touch(exist_ok=True)
 quality_report(root)
 ledger=root/'dataset/canonical_contracts.json';canonical=read_json(ledger) if ledger.exists() else {}
 for item in manifest['models']:
  if item['split']=='final_test':continue
  if stop() or time.time()>=deadline-180 or sum(o.get('accepted',0) for o in completed)>=primary_limit:break
  model_root=root/'dataset/models'/item['repo'].replace('/','--');done=model_root/'complete.json'
  if done.exists():completed.append(read_json(done));continue
  if item['admission']!='allowed':
   append(root/'reports/failure_index.jsonl',{'split':item['split'],'model':item['repo'],'stage':'metadata_admission','reason':item.get('error',item['admission']),'details':item});continue
  admit(root,2*item['expected_download_bytes']+512*1024**2)
  memory=memory_budget()
  if memory['available_bytes'] is None or memory['available_bytes']<6*item['expected_download_bytes']+memory['reserve_bytes']:
   append(root/'reports/failure_index.jsonl',{'model':item['repo'],'stage':'host_memory_admission','reason':'download/load/forward reserve unavailable'});continue
  if shutil.disk_usage(root).free<item['expected_download_bytes']+3*1024**3:raise InputError('disk admission lacks download + dataset reserve')
  with cache.lock() as cache_fd:
   cache.cleanup('pre-model verified readers absent')
   env=dict(os.environ,**cache.environment(),TPL_CACHE_LOCK_FD=str(cache_fd))
   # Process exit is the reader/mmap boundary; parent never loads HF model weights.
   request=root/'reports'/item['repo'].replace('/','--');write_json(request.with_suffix('.request.json'),item)
   timeout=max(1,min(900,deadline-time.time()-90))
   if (model_root/'extraction.json').exists() and (model_root/'fixtures.json').exists():
    for row in read_json(model_root/'fixtures.json'):
     if file_digest(row['fixture'])!=row['fixture_sha256']:raise InputError('retained fixture modified; use new campaign')
    receipt={'returncode':0,'status':'reused_immutable_extraction','readers_exited':True}
   else:receipt=observe([sys.executable,'-m','tplmachine.research.diverse_collection','extract',str(root),'--item',str(request.with_suffix('.request.json'))],request.with_suffix('.extract.log'),timeout=timeout,env=env,pass_fds=(cache_fd,))
   outcome={'model':item['repo'],'split':item['split'],'extract':receipt,'status':'extraction_failed','observed_revision':item['revision']}
   try:
    if receipt['returncode']!=0:
     append(root/'reports/failure_index.jsonl',{'model':item['repo'],'split':item['split'],'stage':'CPU_extract','receipt':receipt})
    else:
     rows=read_json(model_root/'fixtures.json');new=[]
     for row in rows:
      q=row['query_id'];previous=canonical.get(q)
      if previous and previous['split']!=row['split']:
       row['split']='reuse_only';append(root/'reports/duplicate_index.jsonl',{'query_id':q,'origin':row['source'],'model':row['model'],'reason':'cross-split identical contract; reuse-only'})
      elif previous:
       origin={'model':row['model'],'source':row['source']}
       if origin not in previous['origins']:previous['origins'].append(origin)
      else:canonical[q]={'split':row['split'],'origins':[{'model':row['model'],'source':row['source']}]}
      row['novel_contract']=not bool(previous);new.append(row)
     write_json(ledger,canonical);write_json(model_root/'fixtures.json',new)
     # Keep reuse-only labels separate; no fitting is done in this campaign.
     config={'max_measurements':max(0,primary_limit-sum(o.get('accepted',0) for o in completed)),'measurement_policy':POLICY,'candidates_per_query':6,'prepared_queue_jobs':4,'prepared_queue_bytes':512*1024**2,
       'window_budget_s':min(1800,max(1,(deadline-time.time()-180)/max(1,sum(m['split']!='final_test' and m['admission']=='allowed' and not (root/'dataset/models'/m['repo'].replace('/','--')/'complete.json').exists() for m in manifest['models'])))),'deadline_unix':deadline,'device_hard_timeout_s':600}
     accepted,failed=run_queries(new,root/'dataset/measurements'/item['repo'].replace('/','--'),config,stop=stop,phase='diverse-collection')
     for failure in failed:append(root/'reports/failure_index.jsonl',{'model':item['repo'],'split':item['split'],**failure})
     gaps=read_json(model_root/'support_gaps.json');write_json(model_root/'support_gaps.json',[dict(g,split=item['split'],status='measurement_missing',reproduce=[sys.executable,'-m','tplmachine.research.diverse_collection','extract',str(root),'--item',str(request.with_suffix('.request.json'))]) for g in gaps])
     outcome.update(status='processed',selected_contracts=len(new),accepted=len(accepted),failed=len(failed),support_gaps=len(gaps))
     remaining=read_json(root/'dataset/measurements'/item['repo'].replace('/','--')/'diverse-collection-result.json')['remaining']
     outcome['remaining_candidates']=remaining
     write_json(done if not remaining else model_root/'partial.json',outcome)
   finally:
    cache.cleanup('model reader and all measurement workers exited')
   if outcome['status']=='processed':
    # Cache removal must not break fixture loading. Actual NPU work already consumed these fixtures.
    for row in new:
     data=load_fixture(row['fixture'])
     if len(data['args'])!=len(row['contract']['inputs']):raise InputError('cache-independent fixture reproduction failed')
    write_json(model_root/'post_cleanup_reproduction.json',{'passed':True,'tested':len(new),'hf_cache_required':False})
    from .session_recheck import recheck
    recheck(root,item['repo'].replace('/','--'),accepted,config,stop)
   completed.append(outcome)
  quality_report(root);write_json(root/'progress.json',{'phase':'model_complete','models_finished':len(completed),'last_model':item['repo'],'time':time.time(),'stopped':stop()})
 coverage,timing=quality_report(root)
 result={'status':'stopped_by_request' if stop() else ('deadline_reached' if time.time()>=deadline-180 else 'queue_exhausted'),'models_processed':len(completed),'coverage':coverage,'timing':timing,'training_performed':False,'raw_data_preserved':True}
 write_json(root/'result.json',result);return 0


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','extract','stop','status']);p.add_argument('root');p.add_argument('--item');p.add_argument('--deadline',type=float);p.add_argument('--canary-job');a=p.parse_args()
 if a.action=='stop':write_json(Path(a.root)/'STOP.json',{'stop':True,'reason':'user requested','time':time.time()});return 0
 if a.action=='status':
  root=Path(a.root);print(json.dumps(read_json(root/'result.json') if (root/'result.json').exists() else read_json(root/'progress.json')));return 0
 if a.action=='extract':
  item=read_json(a.item);cache=ModelCache(a.root);os.environ.update(cache.environment())
  inherited=os.environ.get('TPL_CACHE_LOCK_FD')
  if inherited:
   fd=int(inherited);st=os.fstat(fd);target=(cache.base/'lifecycle.lock').stat()
   if (st.st_dev,st.st_ino)!=(target.st_dev,target.st_ino):raise InputError('cache lifecycle lock descriptor differs')
   extract(item,a.root,cache.hub)
  else:
   with cache.lock():extract(item,a.root,cache.hub)
  return 0
 try:return collect(a.root,a.deadline,a.canary_job)
 except BlockingIOError:
  print('Campaign already running; no state changed',file=sys.stderr);return 3
 except Exception as exc:
  root=Path(a.root);requested=(root/'STOP.json').exists() and read_json(root/'STOP.json').get('stop') is True
  write_json(root/'result.json',{'status':'stopped_by_request' if requested else 'safe_stop','error':type(exc).__name__,'message':str(exc)[:1500],'training_performed':False,'raw_data_preserved':True})
  try:quality_report(root)
  except Exception as report_error:write_json(root/'reports/report_error.json',{'error':str(report_error)[:500]})
  return 0 if requested else 2

if __name__=='__main__':raise SystemExit(main())
