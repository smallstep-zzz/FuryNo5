"""Compile independent generic graphs, then serial NPU plan/state acceptance."""
import os,json,time
from pathlib import Path
os.environ.setdefault('RAYON_NUM_THREADS','5');os.environ['FXBX_TRACE_STEPS']='1'
import torch
import tclmachine
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
from unittest.mock import patch

class MLP(torch.nn.Module):
    def __init__(self):super().__init__();self.a=torch.nn.Linear(8,12);self.b=torch.nn.Linear(12,8)
    def forward(self,x):return self.b(torch.relu(self.a(x)))+x
class Cell(MLP):
    def forward(self,x,state):
        y=self.b(torch.relu(self.a(x)))+state
        return y,y
class TiedShapes(torch.nn.Module):
    def __init__(self):super().__init__();self.a=torch.nn.Linear(8,8);self.b=torch.nn.Linear(8,8)
    def forward(self,x):return self.b(self.a(x))
class Relu(torch.nn.Module):
    def forward(self,x):return torch.relu(x)

def main():
    import sys
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(93);torch.set_num_threads(2);x=torch.randn(4,8,dtype=torch.bfloat16)
    cases=[('mlp',MLP(),(x,),{}),('cell',Cell(),(x,torch.zeros_like(x)),{'state_inputs':{1:'state_slot'},'state_updates':{'state_slot':1}}),('reused',TiedShapes(),(x,),{}),('relu-edges',Relu(),(torch.tensor([-float('inf'),-10.,-0.,0.,.25,float('inf'),float('nan'),1.],dtype=torch.bfloat16).repeat(4,1),),{})]
    prepared=[]
    for name,model,args,options in cases:
        model=model.bfloat16().eval().requires_grad_(False)
        try:
            result=tclmachine.export_model(model,args,root/(name+'.fxb'),compile_workers=4,**options)
            prepared.append((name,model,args,options,result))
        except Exception as e:
            (root/(name+'-failure.json')).write_text(json.dumps({'status':'compile_failed','error':str(e)}));raise
    rows=[]
    for name,model,args,options,report in prepared:
        try:
            with GraphFXB(root/(name+'.fxb'),weights=model.state_dict()) as runtime:
                with patch('furiosa.torch.compiler.compile',side_effect=AssertionError('load/run must not compile')):
                    reference=model(*args);reference=reference[0] if options else reference
                    with Profiler(str(root/(name+'-trace.json'))):out,=runtime.predict(args[:1])
                    torch.testing.assert_close(out,reference,atol=.02,rtol=.02,equal_nan=True)
                    if name=='relu-edges':assert torch.equal(torch.signbit(out[:,2:4]),torch.signbit(reference[:,2:4]))
                    current=reference
                    for _ in range(10):
                        actual,=runtime.predict(args[:1])
                        current=model(args[0],current)[0] if options else reference
                        torch.testing.assert_close(actual,current,atol=.02,rtol=.02,equal_nan=True)
                    if options:
                        runtime.reset();reset,=runtime.predict(args[:1]);torch.testing.assert_close(reset,reference,atol=.02,rtol=.02)
            events=json.load((root/(name+'-trace.json')).open())['traceEvents']
            tasks=[e for e in events if '::Task' in e.get('name','')];cpu=sum(e.get('name')=='run_by_cpu' for e in events)
            assert tasks and not cpu
            row={'model':name,'status':'passed','regions':report['regions'],'unique_kernels':report['unique_kernels'],'cache_reused':report['reused_kernels'],'task_events':len(tasks),'cpu_routes':cpu,'repeat_calls':10,'state_reset':'passed' if options else 'not_applicable','source_owner':report['contract_owner'],'max_abs_finite':float(torch.nan_to_num(out.float()-reference.float()).abs().max())}
        except Exception as e:row={'model':name,'status':'execution_failed','error':str(e)}
        rows.append(row);(root/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    assert all(r['status']=='passed' for r in rows)
if __name__=='__main__':main()
