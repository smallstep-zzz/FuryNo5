"""Finite useful-work campaign until an absolute deadline; no repeated status polling."""
import argparse,time,sys
from pathlib import Path
from ..io import read_json,write_json
from .jobs import wait
from .pipeline import run_queries
from .manager import fairness
from .data import dataset
from .storage import admit


def run(corpus,root,deadline,previous):
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 if previous:wait(previous)
 rows=[]
 for p in Path(corpus).glob('models/*/fixtures.json'):rows.extend(read_json(p))
 seen={r['query_id'] for r in rows if r['split']=='train'}
 work=fairness(rows,10000,'train')+fairness([r for r in rows if r['query_id'] not in seen],10000,'validation')
 for r in work:r['novel_contract']=True
 remaining=deadline-time.time()
 if remaining<60:return 0
 admit(root)
 write_json(root/'plan.json',{'deadline_unix':deadline,'queries':len(work),'test_labels_unopened':True,'llm_calls':0,'policy':'unique useful contracts only; stop on exhaustion, capacity or unsafe device'})
 accepted,failed=run_queries(work,root,{'candidates_per_query':4,'prepared_queue_jobs':4,'prepared_queue_bytes':512*1024**2,
   'window_budget_s':max(0,remaining-180),'deadline_unix':deadline,'device_hard_timeout_s':600},stop=lambda:time.time()>=deadline-180,phase='until-deadline')
 data=dataset(root);write_json(root/'summary.json',{'accepted':len(accepted),'failed':len(failed),'counts':data['counts'],'finished':time.time()})
 if time.time()<deadline-120 and data['counts']['train_queries']>=8 and data['counts']['validation_queries']>=3:
  from .learning import train
  from .watchdog import observe
  train(data['train'],data['validation'],root/'predictors',threads=8)
  observe([sys.executable,'-m','tplmachine.research.learning','reload-check',str(root/'predictors'),str(root/'predictors/validation_rows.json')],root/'reload.log',timeout=min(60,max(1,deadline-time.time())))
 return 0

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('corpus');p.add_argument('output');p.add_argument('--deadline',type=float,required=True);p.add_argument('--after-job');a=p.parse_args();raise SystemExit(run(a.corpus,a.output,a.deadline,a.after_job))
