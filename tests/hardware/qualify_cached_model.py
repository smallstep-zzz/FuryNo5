"""Independent native FXB qualification for an explicitly scoped cached fixture."""
import argparse,importlib.util,json,sys,time
from pathlib import Path
import torch
from tplmachine.verified_build import build_verified_model

def main():
 p=argparse.ArgumentParser();p.add_argument('--factory-file',required=True);p.add_argument('--case',required=True)
 p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(2)
 r=Path(a.out);r.mkdir(parents=True,exist_ok=False)
 s=importlib.util.spec_from_file_location('qualified_fixture',a.factory_file);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
 model,args,identity=m.fixture(a.case)
 variants=[tuple((x+i*.01) if x.is_floating_point() else x.clone() for x in args) for i in (1,2,3)]
 result=build_verified_model(model,args,r/'model.fxb',validation_inputs=variants,
  atol=.03,rtol=.02,repeats=3,compile_workers=4,replay_timeout=1800,
  source_metadata=identity|{'architecture':type(model).__module__+'.'+type(model).__qualname__},artifact_root=r/'artifacts')
 summary={'status':result['status'],'case':a.case,'identity':identity,'shapes':[list(x.shape) for x in args],
  'seconds':result['seconds'],'build_timings_s':result['build']['timings_s'],
  'unique_kernels':result['build']['unique_kernels'],'calls':len(result['replay']['calls']),
  'cpu_routes':[x['cpu_routes'] for x in result['replay']['calls']],
  'producer_imports':result['replay']['producer_imports'],'compile_attempts':result['replay']['compile_attempts'],
  'fxb':str(r/'model.fxb'),'fxb_sha256':result['fxb_sha256'],
  'scope':'Supplied fixed-shape fixture and output tensors, not full transcription, every context or task accuracy.'}
 (r/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
