"""Bounded concat-family acceptance; use the coordinator's NPU queue."""
import argparse,json,os,time,traceback
from pathlib import Path

os.environ['FXBX_TRACE_STEPS']='1'
import torch
from fxbx import GraphFXB
from furiosa.torch.config import set_cpu_fallback
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model


class Concat(torch.nn.Module):
    def __init__(self,dim):super().__init__();self.dim=dim
    def forward(self,*values):return torch.cat(values,dim=self.dim)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);set_cpu_fallback(False);rows=[]
    cases=[('rank1_axis0',[(3,),(5,)],'bfloat16',0),
           ('rank2_trailing',[(2,3),(2,5)],'float32',-1),
           ('rank3_singletons',[(1,1,7),(1,3,7)],'bfloat16',1),
           ('rank4_internal',[(1,2,3,7),(1,2,1,7)],'float32',2),
           ('rank5_internal',[(1,2,1,3,7),(1,2,1,2,7)],'bfloat16',-2),
           ('single_input',[(2,1,7)],'float32',1)]
    special=torch.tensor([0.,-0.,float('nan'),float('inf'),float('-inf'),1.00390625,1.0001,1e-30])
    for name,shapes,dtype,dim in cases:
        root=a.out/name;root.mkdir();row={'case':name,'shapes':shapes,'dtype':dtype,'dim':dim,'status':'failed'}
        start=time.perf_counter()
        try:
            args=[]
            for i,shape in enumerate(shapes):
                value=torch.empty(shape,dtype=torch.float32)
                value.reshape(-1).copy_(torch.linspace(-1.05+i,1.05+i,value.numel()))
                value.reshape(-1)[:min(value.numel(),special.numel())]=special[:min(value.numel(),special.numel())]
                args.append(value.to(getattr(torch,dtype)))
            args=tuple(args);model=Concat(dim).eval()
            export_model(model,args,root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1)
            row['compile_and_package_s']=time.perf_counter()-start
            variants=[tuple(torch.roll(value.reshape(-1),j+i).reshape(value.shape) for i,value in enumerate(args)) for j in range(5)]
            expected_values=[model(*values) for values in variants]
            with GraphFXB(root/'model.fxb') as runtime,Profiler(str(root/'trace.json')):
                outputs=[runtime.predict(values)[0] for values in variants]
            for actual,expected in zip(outputs,expected_values):
                    assert actual.shape==expected.shape and actual.dtype==expected.dtype,'output ABI differs'
                    bits=torch.int16 if expected.dtype==torch.bfloat16 else torch.int32
                    different=actual.contiguous().view(bits)!=expected.contiguous().view(bits)
                    assert not different.any(),f'{int(different.sum())} output elements differ bitwise'
            events=json.loads((root/'trace.json').read_text())['traceEvents']
            tasks=[event for event in events if '::Task::execution_plan::' in event.get('name','')]
            assert tasks,'no correlated NPU task'
            assert not any('run_by_cpu' in event.get('name','') for event in events),'SDK CPU execution route'
            row.update(status='passed',bitwise=True,repeats=5,npu_task_events=len(tasks),sdk_cpu_routes=0)
        except Exception as exc:
            row['error']=str(exc)[-1600:];(root/'failure.txt').write_text(traceback.format_exc())
        row['wall_s']=time.perf_counter()-start;rows.append(row)
        (a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    if any(row['status']!='passed' for row in rows):raise SystemExit(1)


if __name__=='__main__':main()
