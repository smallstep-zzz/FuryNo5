"""Pinned cached MiniLM acceptance fixture; production paths remain model-independent."""
import argparse,importlib.util,json,time,statistics,sys
from pathlib import Path
import torch
from tplmachine.verified_build import build_verified_model

def main():
 p=argparse.ArgumentParser();p.add_argument('--factory-file',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 root=Path(a.out);root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
 spec=importlib.util.spec_from_file_location('validation_fixture',a.factory_file);module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
 model,inputs,identity=module.fixture('minilm');ids,mask=inputs
 variants=[((ids+1).contiguous(),mask.clone()),(ids.flip(-1).contiguous(),mask.clone()),((ids+2).contiguous(),mask.clone())]
 variants[1][1][:,:mask.shape[-1]//2]=0;variants[2][1][:,::2]=0
 started=time.perf_counter()
 result=build_verified_model(model,inputs,root/'minilm.fxb',validation_inputs=variants,
     atol=.03,rtol=.02,repeats=3,compile_workers=4,replay_timeout=600,
     source_metadata=identity|{'architecture':type(model).__module__+'.'+type(model).__qualname__},
     artifact_root=root/'artifacts')
 from fxbx import GraphFXB,SafeTensorWeights
 from unittest.mock import patch
 import furiosa.torch.compiler as compiler
 def forbidden(*args,**kwargs):raise AssertionError('warm inference must never compile')
 t=time.perf_counter()
 with patch.object(compiler,'compile',forbidden),patch.object(torch,'compile',forbidden):
  with GraphFXB(root/'minilm.fxb',weights=SafeTensorWeights(root/'minilm.fxb.verified/weights')) as runtime:
   load_s=time.perf_counter()-t
   for _ in range(2):runtime.predict(inputs)
   times=[]
   for _ in range(5):
    t=time.perf_counter();actual,=runtime.predict(inputs);times.append(time.perf_counter()-t)
   with torch.no_grad():expected=model(*inputs)
   torch.testing.assert_close(actual,expected,atol=.03,rtol=.02)
   maximum=(actual.float()-expected.float()).abs().max().item()
   similarity=torch.nn.functional.cosine_similarity(actual.float().flatten(),expected.float().flatten(),dim=0).item()
   assert similarity>=.9999,similarity
 summary={'status':'verified_fixed_shape','identity':identity,'shape':list(ids.shape),'dtype':'bfloat16',
     'total_s':time.perf_counter()-started,'build_and_replay_s':result['seconds'],'reload_s':load_s,
     'warm_call_s':times,'warm_median_s':statistics.median(times),'max_abs_error':maximum,'cosine_similarity':similarity,
     'fxb':str(root/'minilm.fxb'),'weights':str(root/'minilm.fxb.verified/weights'),
     'fresh_process_calls':len(result['replay']['calls']),'producer_imports':result['replay']['producer_imports'],
     'compile_attempts':result['replay']['compile_attempts'],'scope':'text encoder hidden states; fixed shape; not all lengths or sentence pooling'}
 (root/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
