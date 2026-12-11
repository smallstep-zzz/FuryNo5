"""Catalog-driven, bounded L2 collection. No LLM loops, training or publishing."""
import argparse,os,json,sys,time,math,sqlite3,hashlib,urllib.request,shutil,datetime,inspect
from pathlib import Path
from ..io import read_json,write_json,file_digest,digest,InputError
from ..contracts import Registry
from .catalog_bridge import catalog,import_catalog,connect,ingest
from .collection_policy import POLICY,StopControl
from .collection_cache import ModelCache,append
from .fixtures import save_fixture
from .l2_rules import oracle
from .pipeline import run_queries
from .storage import admit,usage
from .watchdog import cpu_budget,memory_budget


def sources(c,root):
 import torch
 from torch.nn.utils.fusion import fuse_conv_bn_weights
 root=Path(root);result={}
 for source_id in ('S04','S17'):
  row=c.get(source_id,detail=True);commit=row.get('commit');blob=row.get('blob_sha')
  if not commit or len(commit)!=40:raise InputError('Selected source is not pinned: '+source_id)
  url=f"https://raw.githubusercontent.com/{row['repo']}/{commit}/{row['path']}"
  if '..' in Path(row['path']).parts:raise InputError('Unsafe source path')
  path=root/'sources'/(source_id+Path(row['path']).suffix);path.parent.mkdir(parents=True,exist_ok=True)
  data=path.read_bytes() if path.exists() else urllib.request.urlopen(url,timeout=30).read(256*1024+1)
  if len(data)>256*1024 or hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()!=blob:raise InputError('Source pin mismatch: '+source_id)
  if not path.exists():path.write_bytes(data)
  result[source_id]={'commit':commit,'git_blob_sha':blob,'sha256':file_digest(path),'path':str(path),'copied_into_generated_kernel':False}
 result['S25_local']={'torch':torch.__version__,'function':'torch.nn.utils.fusion.fuse_conv_bn_weights','source_sha256':file_digest(inspect.getsourcefile(fuse_conv_bn_weights))}
 write_json(root/'source_evidence.json',result);return result


def prepare_configs(root):
 from huggingface_hub import HfApi,hf_hub_download
 root=Path(root);cache=ModelCache(root);rows=[]
 with cache.lock():
  cache.preflight();cache.cleanup('L2 configuration-only bootstrap')
  for repo,kind in [('HuggingFaceTB/SmolLM2-135M','gated_mlp'),('Qwen/Qwen2.5-0.5B','gated_mlp'),('microsoft/resnet-18','conv_bn_relu')]:
   path=root/'sources/configs'/(repo.replace('/','--')+'.json')
   if path.exists():
    entry=read_json(path.with_suffix('.provenance.json'))
    if file_digest(path)!=entry['config_sha256']:raise InputError('Pinned config changed')
    rows.append(entry);continue
   info=HfApi().model_info(repo);download=hf_hub_download(repo,'config.json',revision=info.sha,cache_dir=cache.hub)
   path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(download,path)
   entry={'repo':repo,'revision':info.sha,'kind':kind,'split':'validation' if repo=='Qwen/Qwen2.5-0.5B' else 'train','config':str(path),'config_sha256':file_digest(path),'weight_origin':'initialized','observation_kind':'source_instantiated','full_model_quality_validated':False}
   write_json(path.with_suffix('.provenance.json'),entry);rows.append(entry);cache.cleanup('saved independent config; no model weights downloaded')
 return rows


def make_query(root,kind,attrs,dtype,origin,seed=1937):
 import torch
 root=Path(root);torch.manual_seed(seed);kind_t=getattr(torch,dtype)
 if kind=='gated_mlp':
  m,k,n=attrs['rows'],attrs['hidden'],attrs['intermediate']
  if 3*k*n*4>512*1024**2:raise InputError('component tensor budget exceeded')
  args=(torch.randn(m,k,dtype=kind_t),torch.randn(n,k,dtype=kind_t)/math.sqrt(k),torch.randn(n,k,dtype=kind_t)/math.sqrt(k),torch.randn(k,n,dtype=kind_t)/math.sqrt(n));shape=[m,k]
 else:
  a=attrs;x=torch.randn(a['batch'],a['in_channels'],a['spatial'],a['spatial'],dtype=kind_t)
  w=torch.randn(a['out_channels'],a['in_channels']//a['groups'],a['kernel'],a['kernel'],dtype=kind_t)/math.sqrt(a['in_channels']*a['kernel']**2/a['groups'])
  args=tuple([x,w]+([torch.randn(a['out_channels'],dtype=kind_t)/4] if a['bias'] else [])+[torch.randn(a['out_channels'],dtype=kind_t)/3,torch.rand(a['out_channels'],dtype=kind_t)+.25,torch.randn(a['out_channels'],dtype=kind_t),torch.randn(a['out_channels'],dtype=kind_t)/3])
  size=(a['spatial']+2*a['padding']-a['kernel'])//a['stride']+1;shape=[a['batch'],a['out_channels'],size,size]
 c={'family':kind,'state':'stateless','mutation':'none','alias':'independent read-only input tensors; fresh output','attributes':attrs,
    'inputs':[{'shape':list(t.shape),'stride':list(t.stride()),'dtype':dtype,'storage_offset':0} for t in args],'outputs':[{'shape':shape,'dtype':dtype}],
    'precision':{'atol':.02 if dtype=='bfloat16' else 1e-4,'rtol':.02 if dtype=='bfloat16' else 1e-4},'objective':'whole_L2_resident_inputs_to_completed_resident_output'}
 q=digest(c);path=root/'dataset/fixtures'/(q+'.pt');path.parent.mkdir(parents=True,exist_ok=True)
 y,nodes=oracle(c,args)
 if not path.exists():
  admit(root,sum(v.numel()*v.element_size() for v in args)*3);save_fixture(args,y,path,root/'dataset',extras=nodes)
 return {'query_id':q,'contract':c,'fixture':str(path),'fixture_sha256':file_digest(path),'split':origin.get('split','calibration' if origin.get('kind')=='boundary_case' else 'train'),'novel_contract':True,
    'model':origin.get('repo','boundary_case'),'leakage_group':digest({k:origin.get(k) for k in ('repo','revision','config_sha256','kind')}),'structure':'L2_'+kind,'source':{'scenario':'R04' if kind=='gated_mlp' else 'R22','origin':origin,'weight_origin':'initialized','seed':seed,'precision_reference':'float64 accumulation with explicit I/O rounding; not a native kernel claim'}}


def worklist(root,configs,small=False):
 cases=[]
 if small:
  cases.append(make_query(root,'gated_mlp',{'rows':1,'hidden':32,'intermediate':64,'activation':'silu'},'bfloat16',{'kind':'boundary_case'}))
  cases.append(make_query(root,'conv_bn_relu',{'batch':1,'in_channels':8,'out_channels':8,'spatial':16,'kernel':3,'padding':1,'stride':1,'groups':1,'bias':True,'training':False,'running_statistics':True,'eps':1e-5},'bfloat16',{'kind':'boundary_case'}))
  return cases
 for source in configs:
  cfg=read_json(source['config'])
  if source['kind']=='gated_mlp':
   if cfg.get('hidden_act')!='silu':raise InputError('Config activation requires a separate typed builder')
   for m in (1,8,64):
    for dtype in ('bfloat16','float32'):cases.append(make_query(root,'gated_mlp',{'rows':m,'hidden':cfg['hidden_size'],'intermediate':cfg['intermediate_size'],'activation':'silu'},dtype,source))
  else:
   if cfg.get('hidden_act','relu')!='relu':raise InputError('CNN activation needs a separate builder')
   channels=cfg['hidden_sizes']
   for i,c in enumerate(channels[:3]):
    for size in (32,64):
     for bias in (False,True):
      attrs={'batch':1,'in_channels':c,'out_channels':c,'spatial':size,'kernel':3,'padding':1,'stride':1,'groups':1,'bias':bias,'training':False,'running_statistics':True,'eps':1e-5 if i%2==0 else 1e-3}
      for dtype in ('bfloat16','float32'):cases.append(make_query(root,'conv_bn_relu',attrs,dtype,source))
 return cases


def summary(root):
 root=Path(root);records=[read_json(p) for p in (root/'runs').glob('*/prepared/*/measurement.json')]
 good=[r for r in records if r['status']=='measured'];db=connect(root)
 result={'independent_contracts':len({r['query_id'] for r in good}),'different_candidates':len({(r['candidate_id'],r['input_binding_sha256']) for r in good}),
  'main_completed_calls':sum(r.get('execution_count',0) for r in records),'accepted':len(good),'observed_records':len(records),'native_validated':False,'training_performed':False,
  'catalog_counts':{table:db.execute('SELECT count(*) FROM '+table).fetchone()[0] for table in ('research','seeds','local_results')},'storage':usage(root)}
 db.close();write_json(root/'summary.json',result);return result


def run(root,pack,deadline,small=False):
 import torch
 from .session_recheck import recheck
 root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True);root.chmod(0o700)
 import fcntl
 lock=(root/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 stop=StopControl(root);torch.set_num_threads(min(4,cpu_budget()['cpu_total']))
 c=catalog(pack);write_json(root/'catalog_import.json',import_catalog(c,root));write_json(root/'pack_assets.json',{p.name:file_digest(p) for p in Path(pack).iterdir() if p.is_file()})
 evidence=sources(c,root);configs=[] if small else prepare_configs(root)
 policy=dict(POLICY,protocol_version='resident-whole-L2-mean-v1-b30')
 manifest=root/'collection_manifest.json'
 jobs=worklist(root,configs,small);new={'scenarios':['R04','R22'],'queries':[r['query_id'] for r in jobs],'sources':configs,'deadline':deadline,'training':False,'old_data_unchanged':True,'storage_limit_bytes':100_000_000_000}
 if manifest.exists() and read_json(manifest)!=new:raise InputError('Frozen L2 manifest differs; use a new version')
 write_json(manifest,new);write_json(root/'measurement_policy.json',policy);write_json(root/'progress.json',{'phase':'ready','queries':len(jobs),'stop_check_s':300})
 failures=[];registered=0
 for row in jobs:
  if stop() or time.time()>=deadline-180:break
  write_json(root/'progress.json',{'phase':'compile_and_measure','query_id':row['query_id'],'family':row['contract']['family'],'time':time.time()})
  good,bad=run_queries([row],root/'runs'/row['query_id'],{'measurement_policy':policy,'candidates_per_query':6,'prepared_queue_jobs':3,'prepared_queue_bytes':512*1024**2,'window_budget_s':min(900,max(1,deadline-time.time()-180)),'deadline_unix':deadline},stop=stop,phase='catalog-L2')
  ingest(root,good+bad);failures.extend(bad)
  for failure in bad:append(root/'failures.jsonl',{'scenario':row['source']['scenario'],'query_id':row['query_id'],**failure})
  for measured in good:
   meta=read_json(Path(measured['source_path']).parent/'prepare.json');rule_id=digest({'query':row['query_id'],'plan':meta['plan'],'environment':measured['observed_environment']})
   Registry(root/'implementation_registry.json').register({'id':rule_id,'contract':row['contract'],'source_hash':file_digest(Path(__file__).with_name('l2_rules.py')),'dependencies':evidence,'compiler':measured['observed_environment']['packages'],'tests':['independent CPU oracle','NPU trace/completion','fixed intermediate precision','30+ blocks'],'evidence':{'numerical_passed':True,'npu_tasks':measured['npu_tasks'],'unknown_graphs':measured['unknown_graphs'],'path':measured['source_path']},'unsupported':['unmeasured shapes','native source APIs','stateful/inplace execution']});registered+=1
   db=connect(root)
   with db:db.execute('INSERT OR IGNORE INTO rules VALUES(?,?,?,?,?)',(rule_id,row['source']['scenario'],'torch_runnable',file_digest(Path(__file__).with_name('l2_rules.py')),json.dumps({'catalog_candidates':['P01'] if row['contract']['family']=='conv_bn_relu' else ['F04','G01'],'native':False,'measurement':measured['source_path'],'npu_tasks':measured['npu_tasks']})))
   db.close()
  if not small and good:recheck(root,row['query_id'],good,{'measurement_policy':policy,'deadline_unix':deadline},stop)
  summary(root)
 result=summary(root);result.update(status='stopped_by_request' if stop() else ('deadline_reached' if time.time()>=deadline-180 else 'queue_exhausted'),registry_writes=registered,failed_or_unstable=len(failures))
 write_json(root/'result.json',result)
 return 0 if not small or all(any(r['workload']['contract']['family']==f for p in (root/'runs').glob('*/prepared/*/prepare.json') for r in [read_json(p)] if (p.parent/'measurement.json').exists() and read_json(p.parent/'measurement.json')['status']=='measured') for f in ('gated_mlp','conv_bn_relu')) else 2


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','canary','stop','status']);p.add_argument('root');p.add_argument('--pack');p.add_argument('--deadline',type=float);a=p.parse_args();root=Path(a.root)
 if a.action=='stop':write_json(root/'STOP.json',{'stop':True,'time':time.time()});return 0
 if a.action=='status':print(json.dumps(summary(root)));return 0
 try:return run(root,a.pack,a.deadline,small=a.action=='canary')
 except BlockingIOError:return 3
 except Exception as exc:
  import traceback
  write_json(root/'result.json',{'status':'safe_stop','error':type(exc).__name__,'message':str(exc)[:1200],'traceback':traceback.format_exc()[-3000:],'training_performed':False});return 2

if __name__=='__main__':raise SystemExit(main())
