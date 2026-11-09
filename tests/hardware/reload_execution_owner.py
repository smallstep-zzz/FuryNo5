"""Fresh-process native plan acceptance; inputs/weights are small CPU fixtures.

Only fxbX and the installed SDK are available to the loader. No TCLMachine or
compiler may participate in loading or repeated inference.
"""
import importlib.abc
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

os.environ['FXBX_TRACE_STEPS']='1'
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler


class NoProducer(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('tplmachine','tclmachine'):
            raise ImportError('producer is intentionally unavailable during load/run')


def main():
    root=Path(sys.argv[1]);torch.set_num_threads(2);torch.manual_seed(93)
    x=torch.randn(4,8,dtype=torch.bfloat16)
    # Recreate exactly the independent tiny CPU fixtures used by the build job.
    models=[]
    for name,hidden in [('mlp',12),('cell',12),('reused',8)]:
        a=torch.nn.Linear(8,hidden);b=torch.nn.Linear(hidden,8)
        models.append((name,{'a.weight':a.weight.detach().bfloat16(),'a.bias':a.bias.detach().bfloat16(),
                             'b.weight':b.weight.detach().bfloat16(),'b.bias':b.bias.detach().bfloat16()}))
    models.append(('relu-edges',{}))
    sys.meta_path.insert(0,NoProducer());rows=[]
    for name,weights in models:
        edge=name=='relu-edges';stateful=name=='cell'
        value=(torch.tensor([-float('inf'),-10.,-0.,0.,.25,float('inf'),float('nan'),1.],dtype=torch.bfloat16).repeat(4,1) if edge else x)
        def reference(previous):
            if edge:return torch.relu(value)
            y=torch.nn.functional.linear(value,weights['a.weight'],weights['a.bias'])
            if name!='reused':y=torch.relu(y)
            y=torch.nn.functional.linear(y,weights['b.weight'],weights['b.bias'])
            return y+previous if stateful else y+value if name=='mlp' else y
        trace=root/(name+'-reload-trace.json');started=time.perf_counter()
        with patch('furiosa.torch.compiler.compile',side_effect=AssertionError('load/run may not compile')):
            with GraphFXB(root/(name+'.fxb'),weights=weights) as runtime:
                load_s=time.perf_counter()-started;previous=torch.zeros_like(value)
                with Profiler(str(trace)):actual,=runtime.predict((value,))
                expected=reference(previous);torch.testing.assert_close(actual,expected,atol=.02,rtol=.02,equal_nan=True)
                if edge:assert torch.equal(torch.signbit(actual[:,2:4]),torch.signbit(expected[:,2:4]))
                times=[]
                for _ in range(10):
                    previous=expected;started=time.perf_counter();actual,=runtime.predict((value,));times.append(time.perf_counter()-started)
                    expected=reference(previous);torch.testing.assert_close(actual,expected,atol=.02,rtol=.02,equal_nan=True)
                if stateful:
                    runtime.reset();actual,=runtime.predict((value,));torch.testing.assert_close(actual,reference(torch.zeros_like(value)),atol=.02,rtol=.02)
        events=json.loads(trace.read_text())['traceEvents']
        steps={e['name'] for e in events if e.get('name','').startswith('execution_plan::')}
        observed={e['name'].split('::Task::',1)[1] for e in events if '::Task::execution_plan::' in e.get('name','')}
        cpu=sum(e.get('name')=='run_by_cpu' for e in events)
        assert steps and steps==observed and cpu==0,(steps,observed,cpu)
        row={'case':name,'status':'passed','fresh_process':True,'producer_available':False,
             'compile_calls':0,'step_count':len(steps),'npu_confirmed_steps':len(observed),'cpu_routes':cpu,
             'load_s':load_s,'repeat_calls':len(times),'median_request_s':statistics.median(times),
             'timing_scope':'host H2D/kernel dispatch/sync/D2H; trace collection excluded'}
        rows.append(row);(root/'reload-summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)


if __name__=='__main__':main()
