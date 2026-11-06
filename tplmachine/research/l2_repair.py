"""Replay retained failure representatives/plans without downloads or LLM calls."""
import argparse,json,time
from pathlib import Path
from collections import Counter
from ..io import read_json,write_json,file_digest,InputError
from .pipeline import run_queries
from .collection_policy import POLICY,StopControl
from .catalog_bridge import ingest


def category(row,job):
 c=job['workload']['contract'];family=c['family'];dtype=c['inputs'][0]['dtype'];message=row.get('message','')
 if 'fixture tensor integrity failure' in message:return ('integrity',)
 if 'coverage missing' in message:return ('trace',family)
 if 'owner mismatch' in message:return ('ownership',dtype)
 if 'Option::unwrap' in message:return ('compiler_unwrap',dtype)
 if 'L2 candidate violates independent oracle' in message:return ('fold_contract',)
 if 'numerical' in message:return ('precision',family,dtype,bool(job['plan']['partitioned']))
 return ('other',row.get('stage'),family,dtype)


def select(source,all_failed=False):
 source=Path(source);selected={};groups=set();parents={}
 for text in (source/'failures.jsonl').read_text().splitlines():
  row=json.loads(text);job=read_json(source/'runs'/row['query_id']/'prepared'/row['candidate_id']/'job.json');key=category(row,job)
  if not all_failed and key in groups:continue
  groups.add(key);query=job['workload'];q=query['query_id'];selected.setdefault(q,{'query':query,'plans':[]})
  if job['plan'] not in selected[q]['plans']:selected[q]['plans'].append(job['plan'])
  parents.setdefault(q,[]).append({'candidate':row['candidate_id'],'category':key,'plan':job['plan']})
 if not all_failed:
  controls=set()
  for p in sorted(source.glob('runs/*/prepared/*/measurement.json')):
   m=read_json(p)
   if m.get('status')!='measured':continue
   j=read_json(p.parent/'job.json');c=j['workload']['contract'];family=c['family']
   if family in controls or c['inputs'][0]['dtype']!='bfloat16' or j['plan']['partitioned'] or j['plan']['fold_bn'] or j['plan']['pack_gate'] or j['plan']['split']!=1:continue
   controls.add(family);q=j['workload']['query_id'];selected.setdefault(q,{'query':j['workload'],'plans':[]})
   if j['plan'] not in selected[q]['plans']:selected[q]['plans'].append(j['plan'])
   parents.setdefault(q,[]).append({'candidate':m['candidate_id'],'category':['positive_control'],'plan':j['plan']})
 return selected,parents


def run(source,root,deadline,all_failed=False,family=None):
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 import fcntl
 fd=(root/'campaign.lock').open('a');fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 selected,parents=select(source,all_failed)
 if family:selected={q:item for q,item in selected.items() if item['query']['contract']['family']==family};parents={q:parents[q] for q in selected}
 manifest={'source':str(Path(source).resolve()),'parents':parents,'deadline':deadline,'all_failed':all_failed,'family_filter':family}
 p=root/'repair_manifest.json'
 if p.exists() and read_json(p)!=manifest:raise InputError('Use a new repair campaign for changed inputs/deadline')
 write_json(p,manifest);stop=StopControl(root);good=[];bad=[]
 for q,item in selected.items():
  if stop() or time.time()>=deadline-180:break
  query=item['query']
  if file_digest(query['fixture'])!=query['fixture_sha256']:raise InputError('Original fixture changed; do not repair in place')
  write_json(root/'progress.json',{'phase':'reproduction','query_id':q,'groups':parents[q],'completed':len(good)+len(bad),'planned':sum(len(i['plans']) for i in selected.values())})
  a,b=run_queries([query],root/'runs'/q,{'measurement_policy':dict(POLICY,protocol_version='resident-whole-L2-mean-v1-b30'),'candidate_plans':{q:item['plans']},'candidates_per_query':6,'prepared_queue_jobs':3,'prepared_queue_bytes':512*1024**2,'window_budget_s':min(900,max(1,deadline-time.time()-180)),'deadline_unix':deadline},stop=stop,phase='repair')
  good+=a;bad+=b;ingest(root,a+b)
  result={'status':'running','accepted':len(good),'rejected':len(bad),'planned':sum(len(i['plans']) for i in selected.values()),'rejections':dict(Counter((r.get('message','').split('\n')[0] if r.get('stage')!='compile_or_CPU_oracle' else 'preparation') for r in bad)),'records':[{'query_id':r['query_id'],'candidate_id':r['candidate_id'],'status':r['status'],'duration_ns':r['duration_ns'],'npu_tasks':r['npu_tasks']} for r in good],'failures':bad}
  write_json(root/'result.json',result)
 if not good and not bad:result={'accepted':0,'rejected':0}
 result['status']='stopped' if stop() else ('deadline_reached' if time.time()>=deadline-180 else 'queue_exhausted')
 write_json(root/'result.json',result);return 0


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('root');p.add_argument('--deadline',required=True,type=float);p.add_argument('--all-failed',action='store_true');p.add_argument('--family',choices=['gated_mlp','conv_bn_relu']);a=p.parse_args()
 return run(a.source,a.root,a.deadline,a.all_failed,a.family)

if __name__=='__main__':raise SystemExit(main())
