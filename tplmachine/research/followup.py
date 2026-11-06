"""Kernel-completion handoff: existing NPU collector -> CPU fit/reload -> held-out NPU evaluation."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from ..io import read_json,write_json,InputError
from .jobs import wait,wait_process


def run(collection,corpus,root):
 from .data import dataset
 from .learning import train
 from .validation import evaluate_new_models
 root=Path(root);root.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 def phase(name,**extra):write_json(root/'phase.json',{'phase':name,'elapsed_s':time.monotonic()-start,**extra})
 result={'status':'failed','raw_data_retained':True,'llm_calls':0,'long_training_started':False}
 try:
  phase('waiting_for_collection_kernel_event');receipt=wait(Path(collection)/'jobs'/'collection')
  if receipt['status']!='completed':raise InputError('collector failed; retained data, no automatic broad retry')
  data=dataset(collection);write_json(root/'dataset_index.json',data)
  if data['counts']['train_queries']<8 or data['counts']['validation_queries']<3:raise InputError('insufficient verified independent pilot queries')
  phase('short_cpu_training');snapshot=root/'predictors'/'pilot'
  report=read_json(snapshot/'snapshot.json') if (snapshot/'snapshot.json').exists() else train(data['train'],data['validation'],snapshot,threads=8)
  phase('fresh_process_reload')
  with (root/'reload.log').open('w') as log:
   child=subprocess.Popen([sys.executable,'-m','tplmachine.research.learning','reload-check',str(snapshot),str(snapshot/'validation_rows.json')],stdout=log,stderr=subprocess.STDOUT)
   try:code=wait_process(child,120)
   except TimeoutError:
    child.kill();child.wait();raise
   if code:raise InputError('fresh-process predictor reload failed')
  selected=report['selected'];base=report['validation']['M0']['mean_top1_regret'];score=report['validation'][selected]['mean_top1_regret']
  promotion={'selected':selected,'baseline_regret':base,'selected_regret':score,'gain':base-score,'passed':base-score>=.02 and report['validation'][selected].get('informative_pairs',0)>=20}
  write_json(root/'promotion_gate.json',promotion)
  phase('sealed_held_out_NPU_evaluation')
  manifest=read_json(Path(corpus)/'corpus_manifest.json')
  evaluations=evaluate_new_models(root,{'final_queries_per_model':4,'candidates_per_query':4,'window_budget_s':600,'prepared_queue_jobs':4,'prepared_queue_bytes':512*1024**2},manifest,report,corpus=corpus)
  result.update(status='completed',selected=selected,promotion=promotion,new_model_evaluation=evaluations,
    scope='cost predictor pilot, not full-model performance acceptance',long_training_reason='requires useful validated gain and a separate bounded budget')
 except Exception as exc:
  import traceback
  result.update(error=type(exc).__name__,message=str(exc)[:1500],traceback=traceback.format_exc()[-4000:])
 finally:
  result['wall_s']=time.monotonic()-start;write_json(root/'result.json',result);phase('finished',status=result['status'])
 print(json.dumps(result),flush=True);return 0 if result['status']=='completed' else 2

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('collection');p.add_argument('corpus');p.add_argument('output');a=p.parse_args();raise SystemExit(run(a.collection,a.corpus,a.output))
