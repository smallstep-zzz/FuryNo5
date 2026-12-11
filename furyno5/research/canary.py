"""Start real NPU collection from already completed fixtures, without waiting for the corpus."""
import argparse,json
from pathlib import Path
from ..io import read_json,write_json
from .pipeline import run_queries


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('--queries',type=int,default=6);a=p.parse_args();root=Path(a.root)
 rows=[]
 for path in sorted(root.glob('models/*/fixtures.json')):
  rows.extend(r for r in read_json(path) if r['split']=='train')
 selected=[];seen=set()
 for row in rows:
  row['novel_contract']=True;family=row['contract']['family']
  if family not in seen:selected.append(row);seen.add(family)
  if len(selected)>=a.queries:break
 if len(selected)<2:raise RuntimeError('at least two real workload families required')
 config={'candidates_per_query':2,'prepared_queue_jobs':4,'prepared_queue_bytes':512*1024**2,'window_budget_s':600,
         'pause_job':str(root/'jobs/corpus-extraction')}
 accepted,failures=run_queries(selected,root,config,phase='early-canary')
 write_json(root/'early-canary-summary.json',{'accepted':len(accepted),'failures':failures,'queries':len(selected),'families':list(seen)})
 print(json.dumps({'accepted':len(accepted),'failed':len(failures),'families':list(seen)}))
 return 0 if len(accepted)>=4 else 2

if __name__=='__main__':raise SystemExit(main())
