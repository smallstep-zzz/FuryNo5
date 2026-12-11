"""Seal zero-shot candidate scores before opening held-out hardware labels."""
from pathlib import Path
from dataclasses import asdict
from ..io import read_json,write_json,digest
from .pipeline import candidate_jobs,run_queries
from .rules import SchedulePlan
from .features import extract
from .learning import predict,metrics


def evaluate_new_models(root,config,manifest,report,stop=None,corpus=None):
 root=Path(root);corpus=Path(corpus or root);snapshot=root/'predictors'/'pilot';results=[]
 trained=read_json(snapshot/'train_rows.json')+read_json(snapshot/'validation_rows.json')
 seen={r['query_id'] for r in trained};groups={r['leakage_group'] for r in trained}
 for item in manifest['models']:
  if item['split']!='final_test' or (stop and stop()):continue
  path=corpus/'models'/item['repo'].replace('/','--')/'fixtures.json'
  if not path.exists():
   results.append({'model':item['repo'],'status':'missing_extracted_fixture'});continue
  rows=read_json(path);work=[]
  for row in rows:
   if row['query_id'] not in seen and row['leakage_group'] not in groups:work.append(dict(row,novel_contract=True))
   if len(work)>=config.get('final_queries_per_model',4):break
  destination=root/'held_out'/item['repo'].replace('/','--');destination.mkdir(parents=True,exist_ok=True)
  candidates=[]
  for row in work:
   for job in candidate_jobs(row,destination,config.get('candidates_per_query',4)):
    candidates.append({'candidate_id':job['candidate_id'],'query_id':row['query_id'],
      'features':extract(row['contract'],SchedulePlan(**job['plan'])),'plan':job['plan']})
  if not candidates:
   results.append({'model':item['repo'],'status':'no_novel_contracts'});continue
  predictions={name:predict(snapshot,candidates,name).tolist() for name in report['models']}
  # Immutable decision receipt; a resumed run must reproduce scores before measuring.
  seal={'model':item['repo'],'candidate_contracts':candidates,'scores':predictions,'predictor_hash':digest(report),'test_labels_used':False}
  sealpath=destination/'zero_shot_seal.json'
  if sealpath.exists() and read_json(sealpath)!=seal:raise ValueError('held-out prediction seal changed')
  write_json(sealpath,seal)
  measured,failed=run_queries(work,destination,config,stop=stop,phase='zero-shot')
  # Match source plans, independent of environment-derived artifact IDs.
  scores={name:[] for name in predictions};kept=[]
  indexed={(c['query_id'],digest(c['plan'])):i for i,c in enumerate(candidates)}
  for row in measured:
   prep=read_json(Path(row['source_path']).parent/'prepare.json')
   index=indexed[(row['query_id'],digest(prep['plan']))];kept.append(row)
   for name in scores:scores[name].append(predictions[name][index])
  result={'model':item['repo'],'status':'measured' if kept else 'blocked','accepted':len(kept),'failed':len(failed),
    'metrics':{n:metrics(kept,p,rank=n=='M3') for n,p in scores.items()} if kept else {},
    'prediction_seal':str(sealpath),'scope':'isolated real-model contracts; not whole-model deployment validation'}
  write_json(destination/'evaluation.json',result);results.append(result)
 write_json(root/'new_model_evaluation.json',results);return results
