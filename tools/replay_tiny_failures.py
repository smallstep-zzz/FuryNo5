"""Replay deduplicated finite tiny-MM estimator failures, then NPU-check shape bounds."""
import argparse,json,os,sqlite3,subprocess,sys,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tplmachine.io import write_json
from tplmachine.research.campaign_worker import proof
from tplmachine.research.improvement_model import tiny_ve_supported


def main():
 p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--output',required=True);p.add_argument('--group',required=True);a=p.parse_args()
 root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
 db=sqlite3.connect(Path(a.data_root)/'improvement.sqlite');cases={};occurrences=0
 for raw, in db.execute('SELECT record FROM issues WHERE group_id=?',(a.group,)):
  row=json.loads(raw);context=row.get('context',{});shape=context.get('shape',[])
  if len(shape)==3 and tiny_ve_supported(shape):occurrences+=1;cases.setdefault(tuple(shape),context)
 db.close()
 builder_lock=threading.Lock()
 def compile_case(item,retry=False):
  import torch,furiosa.tcl as tcl
  from tplmachine.research.tiny_mm import mm
  from tplmachine.research import tiny_mm
  shape,context=item;folder=root/('-'.join(map(str,shape)));folder.mkdir(exist_ok=retry);source=folder/'kernel.tc'
  try:
   with builder_lock:source.write_text(tcl.specialize_kernel(mm,dict(zip(('M','K','N'),shape))).dsl)
   with (folder/('compile-retry.log' if retry else 'compile.log')).open('w') as log:
    cost=subprocess.run(['furiosa-tcc','--evaluate-tcl','--target-npu','renegade-8pe',str(source)],stdout=subprocess.PIPE,stderr=log,text=True,timeout=90)
    compiled=subprocess.run(['furiosa-tcc','--target-npu','renegade-8pe','--output',str(folder/'kernel.edf'),str(source)],stdout=log,stderr=log,timeout=900 if retry else 90) if cost.returncode==0 else None
   passed=cost.returncode==0 and cost.stdout.strip().isdigit() and compiled and compiled.returncode==0
   result={'shape':shape,'status':'compiled' if passed else 'failed','cycles':int(cost.stdout) if passed else None,'model':context.get('model')}
   if passed:
    write_json(folder/'context.json',context)
    write_json(folder/'prepared.json',{'task':dict(context,shape=shape),'source':proof(source),'edf':proof(folder/'kernel.edf'),'source_config':proof(folder/'context.json'),'template':proof(tiny_mm.__file__)})
   return result
  except Exception as exc:return {'shape':shape,'status':'failed','error':str(exc)[:500]}
 # Serialize the global EDSL builder; independent compiler subprocesses overlap.
 with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(compile_case,sorted(cases.items())))
 for i,row in enumerate(rows):
  if row['status']=='failed' and 'timed out' in row.get('error',''):
   repaired=compile_case((tuple(row['shape']),cases[tuple(row['shape'])]),retry=True)
   repaired['previous_failure']=row;repaired['retry_after_cpu_drain']=True;rows[i]=repaired
 bounds={}
 for row in rows:
  if row['status']=='compiled':
   shape=row['shape'];pair=tuple(shape[1:])
   if pair not in bounds or shape[0]>bounds[pair]['shape'][0]:bounds[pair]=row
 for row in bounds.values():
  folder=root/('-'.join(map(str,row['shape'])))
  with (folder/'npu.log').open('w') as log:
   try:
    child=subprocess.run([sys.executable,'-m','tplmachine.research.campaign_worker','execute','--prepared',str(folder/'prepared.json'),'--output',str(folder/'npu')],stdout=log,stderr=subprocess.STDOUT,timeout=90)
    audit=json.loads((folder/'npu/result.json').read_text());row['npu']={k:audit.get(k) for k in ('status','shape','numerical','coverage','first_error')}
   except Exception as exc:row['npu']={'status':'failed','error':str(exc)[:300]}
 result={'occurrences':occurrences,'unique_shapes':len(rows),'compiled':sum(r['status']=='compiled' for r in rows),'npu_bounds':list(bounds.values()),'rows':rows,'scope':'finite initialized corpus; no model weights; not hardware latency labels'}
 write_json(root/'result.json',result);print(json.dumps({k:result[k] for k in ('occurrences','unique_shapes','compiled')}))
if __name__=='__main__':main()
