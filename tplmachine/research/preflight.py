"""CPU-only offline model preflight. Trusted factory returns (model, inputs, provenance)."""
import argparse,importlib,importlib.util,json,os,subprocess,sys,traceback,time
from hashlib import sha256
from pathlib import Path

def write(path,row):
 path=Path(path);temp=path.with_suffix('.tmp');temp.write_text(json.dumps(row,indent=2,default=str));temp.replace(path)

def implementation_identity():
 """Describe loaded producer/consumer code without changing capability gates."""
 modules={}
 def source(name):
  record={'path':None,'sha256':None}
  try:
   module=importlib.import_module(name);modules[name]=module
   path=Path(module.__file__).resolve();record['path']=str(path)
   if path.suffix=='.py':record['sha256']=sha256(path.read_bytes()).hexdigest()
  except Exception as exc:
   record['error']={'type':type(exc).__name__,'message':str(exc)[:300]}
  return record
 producer={name:source(name) for name in ('tplmachine','tplmachine.execution_plan','tplmachine.static_values')}
 consumer={name:source(name) for name in ('fxbx','fxbex.execution_fxb')}
 execution=getattr(modules.get('fxbx'),'ExecutionFXB',None)
 consumer['execution_class']=None if execution is None else f'{execution.__module__}.{execution.__qualname__}'
 consumer['feature_flags']={name:{'present':hasattr(execution,name),'value':getattr(execution,name,None)}
   for name in ('supports_zero_input_kernels','supports_frozen_buffer_guards')}
 return {'schema':'tclmachine.preflight-implementation.v1','producer':producer,'consumer':consumer}

def worker(factory,case,root):
 started=time.monotonic();fixture_done=None
 root.mkdir(parents=True,exist_ok=True);row={'case':case,'status':'running','stage':'fixture','npu_execution':'not_run','compilation':'not_run',
  'implementation_identity':implementation_identity()};write(root/'result.json',row)
 try:
  import torch
  torch.set_num_threads(2)
  from ..execution_plan import export_model
  from ..edf_export import EDFExportError
  from unittest.mock import patch
  module,attribute=factory.rsplit(':',1)
  if module.endswith('.py'):
   spec=importlib.util.spec_from_file_location('_tcl_preflight_fixture',Path(module).resolve())
   loaded=importlib.util.module_from_spec(spec);sys.modules[spec.name]=loaded;spec.loader.exec_module(loaded)
  else:loaded=importlib.import_module(module)
  model,inputs,identity=getattr(loaded,attribute)(case)
  count=sum(p.numel() for p in model.parameters())
  if count>20_000_000_000:raise ValueError('20B model cap exceeded')
  fixture_done=time.monotonic()
  row.update(stage='preflight',identity=identity,parameters=count);write(root/'result.json',row)
  # A regression in the early-return boundary must fail rather than compile or
  # allocate on a device. These guards are diagnostic, not runtime fallback.
  with patch('tplmachine.execution_plan._compile_groups',side_effect=AssertionError('preflight must never compile')),patch('fxbex.execution_fxb.ExecutionFXB.__init__',side_effect=AssertionError('preflight must never load NPU')):
   r=export_model(model,tuple(inputs),root/'model.fxb',preflight_only=True,
       source_metadata={**identity,'architecture':type(model).__qualname__})
  row.update(status=r['status'])
 except Exception as exc:
  status='environment_failed' if isinstance(exc,ImportError) else 'fixture_failed' if row['stage']=='fixture' else 'worker_failed' if isinstance(exc,AssertionError) else 'blocked'
  row.update(status=status,error_type=type(exc).__name__,error=str(exc)[:1200]);(root/'failure.txt').write_text(traceback.format_exc())
 preflight=root/'model.fxb.plan/preflight.json'
 if preflight.exists():
  r=json.loads(preflight.read_text());row.update(gaps=sum(r['counts'].values()) if 'counts' in r else (0 if r.get('status')=='admitted_not_compiled' else None),
       groups=r.get('distinct_failure_groups',0),first_failures=r.get('first_failures',[])[:2])
 row['timings_s']={'total':time.monotonic()-started,'fixture_and_import':fixture_done-started if fixture_done is not None else None,'preflight':time.monotonic()-fixture_done if fixture_done is not None else None}
 write(root/'result.json',row)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--factory',required=True,help='trusted module:function or /path.py:function; cached weights and intake limits required')
 p.add_argument('--cases',nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--timeout',type=int,default=900);p.add_argument('--worker',action='store_true');a=p.parse_args()
 if a.worker:worker(a.factory,a.cases[0],a.out);return
 if not 1<=len(a.cases)<=64 or a.timeout<1:p.error('1..64 cases and positive timeout required')
 a.out.mkdir(parents=True,exist_ok=False);rows=[]
 env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
 for case in dict.fromkeys(a.cases):
  if not case or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in case):raise ValueError('case must be a simple fixture identifier')
  root=a.out/case;root.mkdir()
  with (root/'worker.log').open('w') as log:
   try:
    r=subprocess.run([sys.executable,'-m','tplmachine.research.preflight','--worker','--factory',a.factory,'--cases',case,'--out',str(root)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout)
    code=r.returncode
   except subprocess.TimeoutExpired:code=124
  result=root/'result.json';row=json.loads(result.read_text()) if result.exists() else {'case':case}
  if code or row.get('status')=='running' or not result.exists():
   row.update(status='worker_failed',exit_code=code,npu_execution='not_run',compilation='not_run');write(result,row)
  rows.append(row);write(a.out/'summary.json',rows)
  print(json.dumps({k:row.get(k) for k in ('case','status','gaps','groups','exit_code')},default=str),flush=True)
 failed=any(r['status'] in ('worker_failed','fixture_failed','environment_failed') for r in rows)
 write(a.out/'completion.json',{'mode':'cpu_only_preflight','status':'failed' if failed else 'completed_with_gaps' if any(r['status']=='blocked' for r in rows) else 'admitted_not_compiled','cases':len(rows),'npu_execution':'not_run','compilation':'not_run'})
 if failed:raise SystemExit(1)
if __name__=='__main__':main()
