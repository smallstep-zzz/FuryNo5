"""Staged short-first campaign; detached lifetime, frozen splits, no LLM experiment loop."""
import argparse,json,os,signal,subprocess,sys,time,shutil,sqlite3
from pathlib import Path
from ..io import read_json,write_json,digest,file_digest,InputError
from .jobs import launch,wait_process

DEFAULT={'max_wall_s':2400,'max_model_fixtures':48,'canary_queries':6,'pilot_train_queries':36,'pilot_validation_queries':12,
 'extended_train_queries':60,'extended_validation_queries':18,'final_queries_per_model':4,'candidates_per_query':4,
 'prepared_queue_jobs':4,'prepared_queue_bytes':512*1024**2,'window_budget_s':900,'device_hard_timeout_s':600,
 'device_allowlist':['npu2'],'cpu_total':80,'compile_workers':2,'compile_threads':24,'learner_threads':8,
 'publish':False,'llm_calls':0,'promote_min_gain':.02,'long_training_enabled':False}


def source_snapshot(root):
 import tplmachine,fxbex
 destination=Path(root)/'source'
 if destination.exists():return destination
 destination.mkdir(parents=True)
 for package in (tplmachine,fxbex):
  base=Path(package.__file__).parent
  for path in base.rglob('*.py'):
   if '__pycache__' in path.parts:continue
   out=destination/base.name/path.relative_to(base);out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,out)
 write_json(Path(root)/'source_manifest.json',{str(p.relative_to(destination)):file_digest(p) for p in destination.rglob('*.py')})
 return destination


def fairness(rows,limit,split):
 by={}
 for row in rows:
  if row['split']!=split:continue
  by.setdefault(row['model'],[]).append(row)
 selected=[];seen=set()
 while len(selected)<limit and any(by.values()):
  for model,values in sorted(by.items()):
   if not values:continue
   row=values.pop(0)
   if row['query_id'] in seen:continue
   selected.append(row);seen.add(row['query_id'])
   if len(selected)>=limit:break
 return selected


def run(config_path):
 config=read_json(config_path);root=Path(config_path).parent;start=time.monotonic();stopping=False
 def stop(sig,frame):
  nonlocal stopping
  stopping=True;write_json(root/'stop_checkpoint.json',{'signal':sig,'time':time.time(),'policy':'no new admission; in-flight work drains'})
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGHUP,signal.SIG_IGN)
 def halted():return stopping or time.monotonic()-start>config['max_wall_s']
 def phase(name,**extra):write_json(root/'phase.json',{'phase':name,'elapsed_s':time.monotonic()-start,**extra})
 result={'status':'failed','root':str(root),'long_training_started':False,'llm_calls':0}
 try:
  phase('small_training_serialization_reload_smoke')
  smoke=root/'smoke'
  if not (smoke/'fresh_process_reload.json').exists():
   with (root/'smoke.log').open('w') as log:
    child=subprocess.Popen([sys.executable,'-m','tplmachine.research.learning','smoke',str(smoke)],stdout=log,stderr=subprocess.STDOUT)
    if wait_process(child,120):raise InputError('small predictor training/serialization smoke failed')
  from .corpus import freeze,extract_one
  manifest=freeze(root,config);rows=[];extractions=[]
  phase('extract_real_train_validation_models')
  for item in manifest['models']:
   if item['split']=='final_test' or halted():continue
   out=root/'models'/item['repo'].replace('/','--')
   try:extractions.append(extract_one(item,root,manifest))
   except Exception as exc:
    failure={'model':item['repo'],'split':item['split'],'error':type(exc).__name__,'message':str(exc)[:1500]}
    extractions.append(failure);write_json(out/'model_failure.json',failure)
   if (out/'fixtures.json').exists():rows.extend(read_json(out/'fixtures.json'))
   phase('extract_real_train_validation_models',models_done=len(extractions),workloads=len(rows))
  write_json(root/'extraction_results.json',extractions)
  train_queries={r['query_id'] for r in rows if r['split']=='train'}
  for r in rows:r['novel_contract']=r['split']=='train' or r['query_id'] not in train_queries
  write_json(root/'workloads.json',rows)
  if halted():raise InputError('admission deadline/stop reached before NPU canary')
  from .pipeline import run_queries
  canary=[];families=set()
  for r in fairness(rows,10000,'train'):
   family=r['contract']['family']
   if family not in families:canary.append(r);families.add(family)
   if len(canary)>=config['canary_queries']:break
  phase('small_real_NPU_canary',queries=len(canary));canary_config=dict(config,candidates_per_query=2,window_budget_s=300)
  accepted,failed=run_queries(canary,root,canary_config,stop=halted,phase='canary')
  if len(accepted)<4 or len({r['features']['family_code'] for r in accepted})<2:
   raise InputError('NPU canary gate failed; preserve failures, no broad collection/training')
  phase('bounded_pilot_collection')
  train=fairness(rows,config['pilot_train_queries'],'train')
  validation=fairness([r for r in rows if r['novel_contract']],config['pilot_validation_queries'],'validation')
  run_queries(train+validation,root,config,stop=halted,phase='pilot')
  from .data import dataset
  data=dataset(root);write_json(root/'pilot_train_rows.json',data['train']);write_json(root/'pilot_validation_rows.json',data['validation'])
  if len({r['query_id'] for r in data['train']})<8 or len({r['query_id'] for r in data['validation']})<3:
   raise InputError('insufficient independent verified pilot coverage; do not start long training')
  phase('pilot_predictor_comparison')
  snapshot=root/'predictors'/'pilot'
  if not (snapshot/'snapshot.json').exists():
   with (root/'train.log').open('w') as log:
    child=subprocess.Popen([sys.executable,'-m','tplmachine.research.manager','train',str(root)],stdout=log,stderr=subprocess.STDOUT)
    if wait_process(child,180):raise InputError('pilot trainer failed; retained raw evidence/checkpoint')
  report=read_json(snapshot/'snapshot.json');selected=report['selected'];base=report['validation']['M0']['mean_top1_regret'];score=report['validation'][selected]['mean_top1_regret']
  informative=report['validation'][selected].get('informative_pairs',0)
  promotion=selected in ('M2','M3') and base-score>=config['promote_min_gain'] and informative>=20
  write_json(root/'promotion_gate.json',{'selected':selected,'baseline_regret':base,'selected_regret':score,'informative_pairs':informative,
    'promote':promotion,'rule':'>=2 percentage points validation regret gain and >=20 meaningful pairs; test unopened','long_training_enabled':config['long_training_enabled']})
  write_json(root/'active_predictor.json',{'path':str(snapshot),'sha256':file_digest(snapshot/'snapshot.json')})
  phase('frozen_new_model_evaluation',predictor=selected)
  from .validation import evaluate_new_models
  evaluations=evaluate_new_models(root,config,manifest,report,stop=halted)
  result.update(status='completed',pilot_models=sorted({r['model'] for r in data['train']}),selected=selected,
    validation=report['validation'],promotion_gate_passed=promotion,new_model_evaluation=evaluations,
    long_training_reason='disabled until short pilot shows reliable useful gain; no automatic day-long run',
    data_index=str(root/'dataset_index.json'),raw_data_retained=True)
 except Exception as exc:
  import traceback
  result.update(error=type(exc).__name__,message=str(exc)[:1500],traceback=traceback.format_exc()[-6000:])
 finally:
  result.update(wall_s=time.monotonic()-start,finished=time.time());write_json(root/'campaign_result.json',result);phase('finished',status=result['status'])
 return 0 if result['status']=='completed' else 2


def train_step(root):
 from .learning import train
 root=Path(root);report=train(read_json(root/'pilot_train_rows.json'),read_json(root/'pilot_validation_rows.json'),root/'predictors'/'pilot',threads=8)
 with (root/'train-reload.log').open('w') as log:
  child=subprocess.Popen([sys.executable,'-m','tplmachine.research.learning','reload-check',str(root/'predictors'/'pilot'),str(root/'pilot_validation_rows.json')],stdout=log,stderr=subprocess.STDOUT)
  if wait_process(child,120):raise InputError('trained predictor fresh-process reload failed')
 return 0


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['launch','run','train']);p.add_argument('root');p.add_argument('--max-wall-minutes',type=float,default=40);a=p.parse_args()
 if a.action=='run':return run(a.root)
 if a.action=='train':return train_step(a.root)
 root=Path(a.root).resolve();root.mkdir(parents=True,exist_ok=True);config=dict(DEFAULT,max_wall_s=a.max_wall_minutes*60)
 path=root/'campaign_config.json'
 if path.exists() and read_json(path)!=config:raise InputError('immutable campaign configuration differs; use a new campaign')
 if not path.exists():write_json(path,config)
 source=source_snapshot(root);env={'PYTHONPATH':str(source),'RAYON_NUM_THREADS':'24','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'1',
      'HF_HOME':os.environ.get('HF_HOME','/root/.local/share/huggingface'),'HF_HUB_CACHE':os.environ.get('HF_HUB_CACHE','/root/.cache/huggingface/hub')}
 job=root/'jobs'/str(time.time_ns());old=os.environ.get('PYTHONPATH');os.environ['PYTHONPATH']=str(source)
 # Supervisor inherits the immutable source and explicit quotas, not the SSH lifetime.
 saved={k:os.environ.get(k) for k in env};os.environ.update(env)
 old_cwd=os.getcwd();os.chdir(source)
 try:result=launch(job,[sys.executable,'-m','tplmachine.research.manager','run',str(path)])
 finally:
  os.chdir(old_cwd)
  for key,value in saved.items():
   if value is None:os.environ.pop(key,None)
   else:os.environ[key]=value
 print(json.dumps(result),flush=True);return 0

if __name__=='__main__':raise SystemExit(main())
