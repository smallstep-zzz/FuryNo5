"""Qualify a lookup at real checkpoint shape using one named safetensors tensor.

This reads a tensor through safetensors, not checkpoint bytes for operator discovery.
No model ID selects code, no checkpoint dequantization/cast or download is hidden.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import time
import torch
from safetensors import safe_open
from tclmachine import export_model
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler

os.environ['FXBX_TRACE_STEPS']='1'

class Lookup(torch.nn.Module):
    def __init__(self,weight):
        super().__init__();self.table=torch.nn.Embedding.from_pretrained(weight,freeze=True)
    def forward(self,ids):return self.table(ids)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',required=True)
    p.add_argument('--tensor',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--tokens',type=int,default=16);p.add_argument('--repeats',type=int,default=10)
    a=p.parse_args()
    if a.tokens<1 or a.repeats<1:p.error('tokens and repeats must be positive')
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    result={'scope':'one actual checkpoint lookup; not whole-model or full-context acceptance',
            'source':a.weights,'tensor':a.tensor,'status':'started'};started=total_started=time.perf_counter()
    try:
        with safe_open(a.weights,framework='pt',device='cpu') as checkpoint:
            shape=checkpoint.get_slice(a.tensor).get_shape()
            if len(shape)!=2:raise ValueError('lookup needs a 2D table')
            from tplmachine.research.watchdog import memory_budget
            budget=memory_budget();required=4*shape[0]*shape[1]*2+4*1024**3
            if budget['available_bytes'] is None or required>budget['available_bytes']-budget['reserve_bytes']:
                raise ValueError('insufficient host headroom before loading table')
            weight=checkpoint.get_tensor(a.tensor)
        if weight.dtype!=torch.bfloat16:raise ValueError('qualified path requires BF16 checkpoint table, no implicit cast')
        result.update(table_shape=shape,table_dtype=str(weight.dtype),logical_weight_bytes=weight.numel()*weight.element_size(),load_s=time.perf_counter()-started)
        model=Lookup(weight).eval().requires_grad_(False)
        ids=(torch.arange(a.tokens,dtype=torch.int32)*997 % shape[0]).reshape(1,-1)
        result['build']=export_model(model,(ids,),a.out/'lookup.fxb',compile_workers=1)
        started=time.perf_counter()
        with GraphFXB(a.out/'lookup.fxb',weights=model.state_dict()) as runtime:
            result['npu_prepare_s']=time.perf_counter()-started
            with Profiler(str(a.out/'trace.json')):actual,=runtime.predict((ids,))
            torch.testing.assert_close(actual,model(ids),atol=0,rtol=0)
            times=[]
            for index in range(a.repeats):
                changed=(ids+index*31)%shape[0];started=time.perf_counter();actual,=runtime.predict((changed,));times.append(time.perf_counter()-started)
                torch.testing.assert_close(actual,model(changed),atol=0,rtol=0)
            result['npu_resident_weights']=all(t.device.type=='furiosa' for t in runtime.resident.values())
        events=json.loads((a.out/'trace.json').read_text())['traceEvents']
        steps={e['name'] for e in events if e.get('name','').startswith('execution_plan::')}
        confirmed={e['name'].split('::Task::',1)[1] for e in events if '::Task::execution_plan::' in e.get('name','')}
        cpu=sum(e.get('name')=='run_by_cpu' for e in events)
        if not steps or steps!=confirmed or cpu:raise ValueError('NPU trace coverage gate failed')
        result.update(status='passed',npu_confirmed_steps=len(confirmed),cpu_routes=cpu,repeat_calls=len(times),
                      median_request_s=statistics.median(times),max_abs_error=0,
                      timing_scope='host H2D/range-check/kernel/sync/D2H; CPU reference and trace excluded')
    except BaseException as exc:
        result.update(status='failed',error=type(exc).__name__+': '+str(exc)[:1500]);raise
    finally:
        result['seconds']=time.perf_counter()-total_started
        (a.out/'result.json').write_text(json.dumps(result,indent=2,default=str))
        print(json.dumps({k:v for k,v in result.items() if k!='build'}),flush=True)

if __name__=='__main__':main()
