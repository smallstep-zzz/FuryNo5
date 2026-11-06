"""Frozen evidence indexes, duplicate/leakage diagnostics, no weight payloads in Git."""
from pathlib import Path
import statistics
from ..io import read_json,write_json,digest,InputError
from ..evidence import admit


def dataset(root):
 root=Path(root);raw=[];rejected=[];aliases=[]
 for p in sorted((root/'prepared').glob('*/measurement.json')):
  row=read_json(p);check=admit(row,row['expected_environment'])
  row['evidence_admission']=check
  if check['accepted']:
   values=row['samples_ns'];median=statistics.median(values);relative_mad=statistics.median(abs(v-median) for v in values)/median
   if relative_mad>.20:rejected.append({'path':str(p),'reasons':['unstable_timing_relative_MAD_over_20_percent'],'relative_mad':relative_mad})
   else:raw.append(row)
  else:rejected.append({'path':str(p),'reasons':check['reasons']})
 # Shared canonical contracts are explicitly separated from novel-contract validation.
 train_q={r['query_id'] for r in raw if r['split']=='train'}
 train=[r for r in raw if r['split']=='train'];valid=[r for r in raw if r['split']=='validation' and r['query_id'] not in train_q]
 test=[r for r in raw if r['split']=='final_test']
 for r in raw:
  if r['split']=='validation' and r['query_id'] in train_q:aliases.append({'candidate_id':r['candidate_id'],'reason':'seen canonical contract; reuse-only validation'})
 # Aggregate duplicate origins within same query/plan/artifact binding only; do not count repeats as workload groups.
 def unique(rows):
  found={}
  for r in rows:
   key=(r['query_id'],r['artifact_sha256'],r['input_binding_sha256'],digest(r['observed_environment']))
   if key in found:aliases.append({'candidate_id':r['candidate_id'],'same_as':found[key]['candidate_id'],'reason':'exact artifact/input/environment duplicate'})
   else:found[key]=r
  return list(found.values())
 train,valid,test=map(unique,(train,valid,test))
 report={'schema':'tplmachine.dataset-index.v2','train':train,'validation':valid,'final_test':test,
   'rejected':rejected,'duplicate_contracts':aliases,'index_hash':digest(raw),
   'counts':{'raw_accepted':len(raw),'train':len(train),'validation':len(valid),'final_test':len(test),
     'train_queries':len({r['query_id'] for r in train}),'validation_queries':len({r['query_id'] for r in valid})},
   'raw_retained':True,'preprocessing':{'unstable_relative_mad_threshold':.20,'duplicate_policy':'exact query/artifact/input/environment','raw_deleted':False},'test_used_for_fit':False}
 write_json(root/'dataset_index.json',report);return report
