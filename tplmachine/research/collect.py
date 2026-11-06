"""Autonomous bounded real-model collection, optional pilot training, no test label access."""
import argparse,json
from pathlib import Path
from ..io import read_json,write_json
from .pipeline import run_queries
from .manager import fairness
from .data import dataset


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('corpus');p.add_argument('output');p.add_argument('--queries',type=int,default=48);a=p.parse_args()
 corpus,root=Path(a.corpus),Path(a.output);root.mkdir(parents=True,exist_ok=True)
 rows=[]
 for path in sorted(corpus.glob('models/*/fixtures.json')):rows.extend(read_json(path))
 train_q={r['query_id'] for r in rows if r['split']=='train'}
 for r in rows:r['novel_contract']=r['split']=='train' or r['query_id'] not in train_q
 train=fairness(rows,a.queries,'train');valid=fairness([r for r in rows if r['novel_contract']],12,'validation')
 write_json(root/'collection_manifest.json',{'train_queries':[r['query_id'] for r in train],'validation_queries':[r['query_id'] for r in valid],
  'test_labels_unopened':True,'raw_data_root':str(root),'source_corpus':str(corpus)})
 config={'candidates_per_query':4,'prepared_queue_jobs':4,'prepared_queue_bytes':512*1024**2,'window_budget_s':1200,
         'pause_job':str(corpus/'jobs/corpus-extraction')}
 accepted,failed=run_queries(train+valid,root,config,phase='short-pilot')
 data=dataset(root);write_json(root/'collection_summary.json',{'accepted':len(accepted),'failed':len(failed),'dataset_counts':data['counts']})
 print(json.dumps({'accepted':len(accepted),'failed':len(failed),'dataset_counts':data['counts']}),flush=True)
 return 0 if len(accepted)>=8 else 2

if __name__=='__main__':raise SystemExit(main())
