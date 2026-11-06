"""Isolated CPU M0/M1/M2/M3 training, frozen validation selection, safe serialization."""
import json,math,time
from pathlib import Path
from ..io import write_json,read_json,digest,file_digest,InputError
from .features import FEATURES,diagnose_collapse


def vector(rows,post=False):
 import numpy as np
 keys=list(FEATURES)+(['export_ir_op_count','artifact_bytes'] if post else [])
 return np.asarray([[np.nan if r.get('features',{}).get(k) is None else math.log1p(r['features'][k]) for k in keys] for r in rows],dtype=float),keys


def grades(rows):
 import numpy as np
 by={};result=[]
 for r in rows:by.setdefault(r['query_id'],[]).append(r)
 for q,group in sorted(by.items()):
  ordered=sorted(group,key=lambda r:r['duration_ns']);bucket=0;upper=None
  assigned=[]
  for row in ordered:
   samples=np.asarray(row['samples_ns']);median=float(np.median(samples));mad=float(np.median(abs(samples-median)));radius=max(2*mad,.02*median)
   lo,hi=median-radius,median+radius
   if upper is not None and lo>upper:bucket+=1
   upper=max(upper or hi,hi);assigned.append((row,bucket,lo,hi))
  for row,b,lo,hi in assigned:result.append(dict(row,relevance=min(7,bucket-b),noise_band_ns=[lo,hi],noise_policy='2MAD or 2% floor; not calibrated confidence'))
 return result


def rank_matrix(rows):
 import numpy as np
 by={}
 for r in grades(rows):by.setdefault(r['query_id'],[]).append(r)
 used=[];qids=[];excluded=[]
 for q,rs in sorted(by.items()):
  if len(rs)<2 or len({r['relevance'] for r in rs})<2:excluded.append({'query_id':q,'reason':'no distinguishable pair'});continue
  if diagnose_collapse(rs):excluded.append({'query_id':q,'reason':'FeatureCollapse'});continue
  qid=len(set(qids));used.extend(rs);qids.extend([qid]*len(rs))
 if not used:raise InputError('no informative ranking groups')
 x,keys=vector(used);return x,np.array([r['relevance'] for r in used]),np.array(qids),used,excluded


def metrics(rows,predictions,*,rank=False):
 import numpy as np
 by={}
 for r,p in zip(rows,predictions):by.setdefault(r['query_id'],[]).append((r,float(p)))
 regrets=[];pairs=correct=ties=informative=0;trivial_top3=0
 for q,items in by.items():
  if len(items)<2:continue
  best=min(r['duration_ns'] for r,p in items);ordered=sorted(items,key=lambda v:v[1],reverse=rank)
  top=ordered[0][1];selected=[r for r,p in items if math.isclose(p,top,rel_tol=1e-6,abs_tol=1e-8)]
  regrets.append(sum(r['duration_ns'] for r in selected)/len(selected)/best-1)
  if len(items)<=3:trivial_top3+=1
  graded={r['candidate_id']:r['relevance'] for r in grades([r for r,p in items])}
  for i,(a,pa) in enumerate(items):
   for b,pb in items[i+1:]:
    pairs+=1
    if math.isclose(pa,pb,rel_tol=1e-6,abs_tol=1e-8):ties+=1;continue
    if graded[a['candidate_id']]==graded[b['candidate_id']]:continue
    informative+=1;actual=a['duration_ns']-b['duration_ns'];score=pb-pa if rank else pa-pb
    correct+=score*actual>0
 out={'queries':len(by),'mean_top1_regret':float(np.mean(regrets)) if regrets else None,
      'median_top1_regret':float(np.median(regrets)) if regrets else None,'p90_top1_regret':float(np.quantile(regrets,.9)) if regrets else None,
      'informative_pairs':informative,'pair_accuracy':correct/informative if informative else None,
      'prediction_tie_rate':ties/pairs if pairs else None,'top3_trivial_queries':trivial_top3,
      'tie_policy':'expected regret across tied predictions, not candidate-ID tie breaking'}
 if not rank:
  actual=np.array([r['duration_ns'] for r in rows]);pred=np.maximum(1,np.asarray(predictions));rel=abs(pred/actual-1)
  out.update(mape=float(np.mean(rel)),median_relative_error=float(np.median(rel)),p90_relative_error=float(np.quantile(rel,.9)),mean_abs_log_error=float(np.mean(abs(np.log(pred/actual)))))
 return out


def analytical_fit(rows,rich=False):
 import numpy as np
 from scipy.optimize import nnls
 def basis(r):
  f=r['features'];base=[1.,f['useful_flops']/1e9,(f['logical_read_bytes']+f['logical_write_bytes'])/1e6]
  if rich:base += [f['source_op_count'],f['concat_bytes']/1e6,f['materialize_bytes']/1e6,float(f['reduction_size']>=256),math.sqrt(f['useful_flops'])/1e4]
  return base
 x=np.asarray([basis(r) for r in rows]);y=np.asarray([r['duration_ns'] for r in rows]);coef,_=nnls(x,y,maxiter=10000)
 return {'coefficients':coef.tolist(),'rich':rich,'rank':int(np.linalg.matrix_rank(x)),'columns':x.shape[1],
         'identifiability':'effective graph terms; correlated columns are not separate physical costs'}

def analytical_predict(model,rows):
 import numpy as np
 x=[]
 for r in rows:
  f=r['features'];b=[1.,f['useful_flops']/1e9,(f['logical_read_bytes']+f['logical_write_bytes'])/1e6]
  if model['rich']:b += [f['source_op_count'],f['concat_bytes']/1e6,f['materialize_bytes']/1e6,float(f['reduction_size']>=256),math.sqrt(f['useful_flops'])/1e4]
  x.append(b)
 return np.maximum(1,np.asarray(x)@model['coefficients'])


def train(train_rows,valid_rows,output,*,threads=8,smoke=False):
 import numpy as np
 import xgboost as xgb
 if not 1<=threads<=16:raise InputError('learner CPU reservation must be 1..16')
 if not smoke:
  from ..evidence import admit
  for row in train_rows+valid_rows:
   check=admit(row,row.get('expected_environment',{}))
   if not check['accepted']:raise InputError('unverified training evidence: '+','.join(check['reasons']))
  scopes={digest(r['observed_environment']) for r in train_rows+valid_rows}
  if len(scopes)!=1:raise InputError('mixed hardware/backend environments require separate predictors')
 if {r['leakage_group'] for r in train_rows}&{r['leakage_group'] for r in valid_rows}:raise InputError('model architecture leakage')
 if {r['query_id'] for r in train_rows}&{r['query_id'] for r in valid_rows}:raise InputError('canonical contract leakage')
 if any(r['split']!='train' for r in train_rows) or any(r['split']!='validation' for r in valid_rows):raise InputError('frozen split violation')
 output=Path(output);output.mkdir(parents=True,exist_ok=False);start=time.monotonic();records={};models={};schema=None
 write_json(output/'train_rows.json',train_rows);write_json(output/'validation_rows.json',valid_rows)
 write_json(output/'training_config.json',{'threads':threads,'seed':19,'smoke':smoke,'feature_keys':list(FEATURES),'split_policy':'frozen model architecture + canonical contract disjoint'})
 for name,rich in [('M0',False),('M1',True)]:
  model=analytical_fit(train_rows,rich);write_json(output/(name+'.json'),model);prediction=analytical_predict(model,valid_rows)
  records[name]=metrics(valid_rows,prediction);models[name]={'type':'analytical','path':name+'.json'}
 x,keys=vector(train_rows);xv,_=vector(valid_rows);y=np.log([r['duration_ns'] for r in train_rows]);yv=np.log([r['duration_ns'] for r in valid_rows])
 grid=[(2,8)] if smoke else [(2,32),(4,64),(3,128)]
 best=None
 for depth,trees in grid:
  model=xgb.XGBRegressor(n_estimators=trees,max_depth=depth,learning_rate=.06,objective='reg:squarederror',tree_method='hist',n_jobs=threads,random_state=19)
  model.fit(x,y,eval_set=[(xv,yv)],verbose=False);score=metrics(valid_rows,np.exp(model.predict(xv)))
  if best is None or score['mean_abs_log_error']<best[0]:best=(score['mean_abs_log_error'],model,score,depth,trees)
 _,model,score,depth,trees=best;model.save_model(output/'M2.ubj');records['M2']=score;models['M2']={'type':'boosted_latency','path':'M2.ubj','depth':depth,'trees':trees}
 try:
  xr,yr,qr,used,excluded=rank_matrix(train_rows);xrv,yrv,qrv,usedv,excludedv=rank_matrix(valid_rows)
  model=xgb.XGBRanker(n_estimators=8 if smoke else 96,max_depth=3,learning_rate=.05,objective='rank:pairwise',tree_method='hist',n_jobs=threads,random_state=19)
  model.fit(xr,yr,qid=qr,eval_set=[(xrv,yrv)],eval_qid=[qrv],verbose=False);model.save_model(output/'M3.ubj')
  score=metrics(valid_rows,model.predict(xv),rank=True);records['M3']=score;models['M3']={'type':'pairwise_ranker','path':'M3.ubj','training_queries':len(set(qr)),'validation_queries':len(set(qrv)),'excluded':excluded+excludedv}
 except InputError as exc:records['M3']={'status':'insufficient_informative_pairs','reason':str(exc)}
 # Group bootstrap ensemble; only train leakage groups resampled, never validation/test labels.
 members=[];groups=sorted({r['leakage_group'] for r in train_rows});rng=np.random.default_rng(19)
 for member in range(1 if smoke else 3):
  sampled=rng.choice(groups,size=len(groups),replace=True);indices=[i for g in sampled for i,r in enumerate(train_rows) if r['leakage_group']==g]
  m=xgb.XGBRegressor(n_estimators=8 if smoke else 64,max_depth=3,learning_rate=.06,objective='reg:squarederror',tree_method='hist',n_jobs=threads,random_state=member+23)
  m.fit(x[indices],y[indices],verbose=False);path='ensemble-'+str(member)+'.ubj';m.save_model(output/path);members.append(path)
 candidates=[n for n in models if records[n].get('mean_top1_regret') is not None]
 selected=min(candidates,key=lambda n:(records[n]['mean_top1_regret'],records[n].get('mean_abs_log_error',float('inf'))))
 latency_candidates=[n for n in models if 'mean_abs_log_error' in records[n]]
 selected_latency=min(latency_candidates,key=lambda n:records[n]['mean_abs_log_error'])
 report={'schema':'tplmachine.predictors.v1','models':models,'validation':records,'selected':selected,'selected_ranking':selected,'selected_latency':selected_latency,
   'role_policy':'ranking by validation regret; latency by validation absolute log error; no test labels',
   'validation_model_count':len({r['model'] for r in valid_rows}) if all('model' in r for r in valid_rows) else None,'feature_keys':keys,
   'train_rows':len(train_rows),'valid_rows':len(valid_rows),'train_queries':len({r['query_id'] for r in train_rows}),
   'training_groups':groups,'validation_groups':sorted({r['leakage_group'] for r in valid_rows}),
   'train_data_hash':digest(train_rows),'valid_data_hash':digest(valid_rows),'ensemble':members,'ensemble_scope':'group bootstrap disagreement, not calibrated confidence',
   'M5_gate':'not trained: need diverse verified multi-operator subgraph/edge corpus; isolated nodes are insufficient',
   'wall_s':time.monotonic()-start,'threads':threads,'library_version':xgb.__version__,'test_labels_used':False}
 write_json(output/'snapshot.json',report)
 # Always reload and predict in this process; manager separately runs a fresh-process check before promotion.
 for name in models:
  p=predict(output,valid_rows,name);assert len(p)==len(valid_rows) and np.isfinite(p).all()
 return report


def predict(root,rows,name=None,*,role='ranking'):
 import numpy as np
 if role not in ('ranking','latency'):raise InputError('prediction role must be ranking or latency')
 root=Path(root);snapshot=read_json(root/'snapshot.json');name=name or snapshot.get('selected_'+role,snapshot['selected']);spec=snapshot['models'][name]
 if spec['type']=='analytical':return analytical_predict(read_json(root/spec['path']),rows)
 import xgboost as xgb
 model=xgb.XGBRanker() if spec['type']=='pairwise_ranker' else xgb.XGBRegressor();model.load_model(root/spec['path']);x,_=vector(rows);score=model.predict(x)
 return score if spec['type']=='pairwise_ranker' else np.exp(score)


def smoke(output):
 import numpy as np
 rows=[]
 for g in range(12):
  for variant in range(4):
   f={k:0 for k in FEATURES};f.update(m=16+g,n=64,k=64,split=variant+1,source_op_count=variant+1,graph_submission_count=1,useful_flops=(16+g)*64*128,logical_read_bytes=8192*(variant+1),logical_write_bytes=2048,concat_bytes=2048*variant,scratch_bytes=4096)
   value=1e5+variant*2e4+g*1000
   rows.append({'query_id':'synthetic-'+str(g),'candidate_id':str(variant),'leakage_group':'synthetic-arch-'+str(g),
      'split':'train' if g<9 else 'validation','features':f,'duration_ns':value,'samples_ns':[value]*7})
 report=train(rows[:36],rows[36:],output,threads=2,smoke=True)
 if 'M3' not in report['models']:raise InputError('smoke ranker not trained')
 import subprocess,sys
 with (Path(output)/'reload.log').open('w') as log:subprocess.run([sys.executable,'-m','tplmachine.research.learning','reload-check',str(output),str(Path(output)/'validation_rows.json')],check=True,stdout=log,stderr=subprocess.STDOUT)
 write_json(Path(output)/'smoke_complete.json',{'status':'passed','source':'synthetic CPU API test; no NPU claim','selected':report['selected']})
 return report

if __name__=='__main__':
 import sys
 if sys.argv[1]=='smoke':
  report=smoke(sys.argv[2]);print(json.dumps({'source':'synthetic CPU API smoke','models':list(report['models']),'selected':report['selected'],'status':'passed'}))
 elif sys.argv[1]=='reload-check':
  root=Path(sys.argv[2]);rows=read_json(sys.argv[3]);s=read_json(root/'snapshot.json')
  for name in s['models']:p=predict(root,rows,name);assert len(p)==len(rows)
  write_json(root/'fresh_process_reload.json',{'passed':True,'models':list(s['models'])})
