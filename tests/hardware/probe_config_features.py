"""Config-sized feature probes, never loading a full model or its weights."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
import traceback

os.environ.setdefault('RAYON_NUM_THREADS','5')
os.environ.setdefault('OMP_NUM_THREADS','2')
import torch
from furiosa.torch.profiler import Profiler
from tplmachine.direct_runtime import prepare_model
from tplmachine.research.npu_lease import npu_lease
from tplmachine.evidence import coverage


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    c=json.loads(a.config.read_text());text=c.get('text_config',c)
    # Test fixtures use the implementation declared by this source config. This
    # module family is not a production model selector or a support exception.
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm,Qwen3_5RMSNormGated,apply_rotary_pos_emb
    assert c['model_type']=='qwen3_5'
    torch.set_num_threads(2);torch.manual_seed(71)
    def rand(*shape):return torch.randn(*shape,dtype=torch.bfloat16)
    class Rotary(torch.nn.Module):
        def forward(self,q,k,cos,sin):return apply_rotary_pos_emb(q,k,cos,sin)
    hidden=text['hidden_size'];dim=text['head_dim'];heads=text['num_attention_heads'];kv=text['num_key_value_heads']
    linear=text['linear_value_head_dim'];linear_heads=text['linear_num_value_heads']
    rotary_dim=int(dim*text.get('rope_parameters',{}).get('partial_rotary_factor',text.get('partial_rotary_factor',1)))
    cases=[('rms_norm',Qwen3_5RMSNorm(hidden), (rand(1,8,hidden),)),
           ('gated_rms_norm',Qwen3_5RMSNormGated(linear), (rand(1,linear_heads,linear),rand(1,linear_heads,linear))),
           ('rotary',Rotary(),(rand(1,heads,8,dim),rand(1,kv,8,dim),rand(1,8,rotary_dim),rand(1,8,rotary_dim)))]
    rows=[]
    for name,model,args in cases:
        root=a.out/name;root.mkdir();row={'feature':name,'input_shapes':[list(x.shape) for x in args],
            'source_model_type':c['model_type'],'scope':'synthetic feature only; no whole-model/checkpoint/quality claim'}
        prepared=None
        try:
            model=model.bfloat16().eval().requires_grad_(False)
            for param in model.parameters():
                with torch.no_grad():param.uniform_(-.1,.1)
            prepared=prepare_model(model,args,artifact_root=root/'artifacts',defer_device=True)
            row['prepare']=prepared.report
            expected=model(*args);expected=expected if isinstance(expected,tuple) else (expected,)
            with npu_lease() as lease:
                prepared.activate()
                with Profiler(str(root/'trace.json')):actual=prepared(*args)
                for x,y in zip(actual,expected):torch.testing.assert_close(x,y,atol=.025,rtol=.025)
                samples=[]
                for i in range(5):
                    changed=tuple(x+(i+1)*.015625 for x in args);wanted=model(*changed);wanted=wanted if isinstance(wanted,tuple) else (wanted,)
                    start=time.perf_counter();got=prepared(*changed);samples.append(time.perf_counter()-start)
                    for x,y in zip(got,wanted):torch.testing.assert_close(x,y,atol=.025,rtol=.025)
                prepared.close();prepared=None
            events=json.loads((root/'trace.json').read_text())['traceEvents']
            cov=coverage(events,1);tasks=cov['npu_tasks']
            cpu=sum(e.get('name')=='run_by_cpu' for e in events)
            assert tasks>0 and cov['unknown_graphs']==0 and cpu==0
            row.update(status='passed',npu_tasks=tasks,coverage=cov,cpu_routes=cpu,repeats=5,warm_completed_host_call_median_s=statistics.median(samples),queue_wait_excluded_s=lease['wait_s'])
        except Exception as error:
            (root/'failure.txt').write_text(traceback.format_exc())
            frames=[{'file':f.filename,'line':f.lineno,'function':f.name} for f in traceback.extract_tb(error.__traceback__)[-4:]]
            row.update(status='failed',error_type=type(error).__name__,error=str(error)[-1200:] or repr(error),failure_frames=frames,npu_execution='not_accepted')
        finally:
            if prepared is not None:prepared.close()
        rows.append(row);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps({k:v for k,v in row.items() if k!='prepare'}),flush=True)


if __name__=='__main__':main()
