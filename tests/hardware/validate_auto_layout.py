"""Qualify automatic closed layout extraction through the unchanged public API."""
import json,os,sys
from pathlib import Path
import torch
from tclmachine import export_model
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
os.environ['FXBX_TRACE_STEPS']='1'

class Layout(torch.nn.Module):
    def forward(self,x):return x[None].expand(2,4,8)[:,1:3].contiguous()

def main():
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    model=Layout().eval();prepared=[];rows=[]
    for dtype in (torch.bfloat16,torch.float32,torch.int32):
        name=str(dtype).split('.')[-1];x=torch.arange(32,dtype=dtype).reshape(4,8)
        result=export_model(model,(x,),root/(name+'.fxb'),compile_workers=1)
        assert result['regions']==1
        prepared.append((name,x,result))
    for name,x,result in prepared:
        with GraphFXB(root/(name+'.fxb')) as runtime:
            with Profiler(str(root/(name+'-trace.json'))):actual,=runtime.predict((x,))
            for index in range(10):
                changed=x+index;actual,=runtime.predict((changed,));expected=model(changed)
                bits=torch.int16 if name=='bfloat16' else torch.int32
                assert torch.equal(actual.view(bits),expected.view(bits))
        events=json.loads((root/(name+'-trace.json')).read_text())['traceEvents']
        npu=sum('::Task::execution_plan::' in e.get('name','') for e in events);cpu=sum(e.get('name')=='run_by_cpu' for e in events)
        assert npu and not cpu
        rows.append({'dtype':name,'status':'passed','regions':result['regions'],'npu_task_events':npu,'cpu_routes':cpu,'repeat_calls':10})
        (root/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows[-1]),flush=True)

if __name__=='__main__':main()
