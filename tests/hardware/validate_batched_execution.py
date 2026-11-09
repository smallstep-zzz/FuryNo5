"""Generic rank3 EDF acceptance: reusable kernels, never a model-ID workaround."""
import json
import os
from pathlib import Path
import sys
import torch
from tclmachine import export_model
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from unittest.mock import patch

os.environ['FXBX_TRACE_STEPS']='1'

class MLP(torch.nn.Module):
    def __init__(self,bias):
        super().__init__();self.a=torch.nn.Linear(8,12,bias=bias);self.b=torch.nn.Linear(12,8,bias=bias)
    def forward(self,x):return torch.relu(self.b(torch.relu(self.a(x)))+x)

class BMM(torch.nn.Module):
    def forward(self,x,y):return torch.bmm(x,y)

def main():
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(314)
    x=torch.randn(2,4,8,dtype=torch.bfloat16)
    cases=[('biased',MLP(True),(x,)),('unbiased',MLP(False),(x,)),
           ('bmm',BMM(),(x,torch.randn(2,8,6,dtype=torch.bfloat16)))]
    prepared=[];rows=[]
    for name,model,args in cases:
        model=model.bfloat16().eval().requires_grad_(False)
        report=export_model(model,args,root/(name+'.fxb'),compile_workers=4)
        prepared.append((name,model,args,report))
    for name,model,args,report in prepared:
        with patch('furiosa.torch.compiler.compile',side_effect=AssertionError('runtime compile forbidden')):
            with GraphFXB(root/(name+'.fxb'),weights=model.state_dict()) as runtime:
                reference=model(*args)
                with Profiler(str(root/(name+'-trace.json'))):actual,=runtime.predict(args)
                torch.testing.assert_close(actual,reference,atol=.02,rtol=.02)
                for _ in range(10):
                    changed=tuple(a+torch.tensor(.03125,dtype=a.dtype) for a in args)
                    actual,=runtime.predict(changed);torch.testing.assert_close(actual,model(*changed),atol=.02,rtol=.02)
        events=json.loads((root/(name+'-trace.json')).read_text())['traceEvents']
        steps={e['name'] for e in events if e.get('name','').startswith('execution_plan::')}
        npu={e['name'].split('::Task::',1)[1] for e in events if '::Task::execution_plan::' in e.get('name','')}
        cpu=sum(e.get('name')=='run_by_cpu' for e in events)
        assert steps==npu and len(steps)==report['regions'] and cpu==0
        row={'case':name,'status':'passed','shape':[list(a.shape) for a in args],
             'dtype':'bfloat16','regions':len(steps),'unique_edfs':report['unique_kernels'],
             'npu_confirmed_steps':len(npu),'cpu_routes':cpu,'changed_input_calls':10}
        rows.append(row);(root/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)

if __name__=='__main__':main()
