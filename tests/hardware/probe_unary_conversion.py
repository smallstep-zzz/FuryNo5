"""Small exp/type_as acceptance; run only through the coordinator's NPU queue."""
import argparse,json,os,time,traceback
from unittest.mock import patch
from pathlib import Path

os.environ['FXBX_TRACE_STEPS']='1'
import torch
from fxbx import GraphFXB
from furiosa.torch.config import set_cpu_fallback
from furiosa.torch.profiler import Profiler
from tplmachine.execution_plan import export_model


class Unary(torch.nn.Module):
    def __init__(self,operation):super().__init__();self.operation=operation
    def forward(self,x,reference=None):
        return torch.exp(x) if self.operation=='exp' else x.type_as(reference)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--operation',choices=('exp','type_as'));a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);set_cpu_fallback(False);rows=[]
    dtypes=(torch.bfloat16,torch.float32)
    cases=[('exp',source,source) for source in dtypes]
    cases += [('type_as',source,target) for source in dtypes for target in dtypes]
    if a.operation:cases=[c for c in cases if c[0]==a.operation]
    values=torch.tensor([0.,-0.,1.00390625,-1.00390625,1.01171875,-1.01171875,
        1e-30,-1e-30,float('inf'),float('-inf'),float('nan'),88.,89.,-90.,-100.,-104.])
    for operation,source,target in cases:
        name=f'{operation}_{str(source).split(".")[-1]}_{str(target).split(".")[-1]}'
        root=a.out/name;root.mkdir();atol,rtol=(0.,.01 if source==torch.bfloat16 else 3e-5) if operation=='exp' else (0.,0.)
        row={'case':name,'operation':operation,'shape':[2,3,7],'input_dtype':str(source),
            'output_dtype':str(target),'status':'failed','tolerance':{'atol':atol,'rtol':rtol}}
        start=time.perf_counter()
        try:
            x=torch.cat((values,torch.linspace(-6,6,26))).to(source).reshape(2,3,7)
            args=(x,) if operation=='exp' else (x,torch.zeros(5,dtype=target))
            model=Unary(operation).eval()
            from tplmachine.pointwise_rules import TARGETS,RESEARCH_TARGETS
            with patch.dict(TARGETS,RESEARCH_TARGETS if operation=='exp' else {}):
                export_model(model,args,root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1)
            row['compile_and_package_s']=time.perf_counter()-start
            max_abs=0.;max_relative=0.;nonidentical=0;minimum_nonzero=None
            variants=[]
            for i in range(5):
                value=x.clone() if i==0 else x+i*.03125
                variants.append((value,) if operation=='exp' else (value,torch.full((5,),float('nan') if i%2 else i,dtype=target)))
            expected_values=[model(*args) for args in variants]
            with GraphFXB(root/'model.fxb') as runtime,Profiler(str(root/'trace.json')):
                outputs=[runtime.predict(args)[0] for args in variants]
            for actual,expected in zip(outputs,expected_values):
                    assert actual.dtype==expected.dtype and actual.shape==expected.shape,'output ABI differs'
                    finite=torch.isfinite(actual)&torch.isfinite(expected)
                    error=(actual[finite].double()-expected[finite].double()).abs()
                    if error.numel():max_abs=max(max_abs,error.max().item())
                    nonzero=finite&(expected!=0)
                    if nonzero.any():
                        magnitudes=expected[nonzero].double().abs()
                        minimum_nonzero=min(minimum_nonzero,magnitudes.min().item()) if minimum_nonzero is not None else magnitudes.min().item()
                        relative=(actual[nonzero].double()-expected[nonzero].double()).abs()/magnitudes
                        max_relative=max(max_relative,relative.max().item())
                    nonidentical+=int((~((actual==expected)|(torch.isnan(actual)&torch.isnan(expected)))).sum())
                    torch.testing.assert_close(actual,expected,atol=atol,rtol=rtol,equal_nan=True)
                    zero=expected==0
                    assert torch.equal(torch.signbit(actual[zero]),torch.signbit(expected[zero])),'zero sign differs'
            events=json.loads((root/'trace.json').read_text())['traceEvents']
            tasks=[e for e in events if '::Task::execution_plan::' in e.get('name','')]
            assert tasks,'no correlated NPU task'
            assert not any('run_by_cpu' in e.get('name','') for e in events),'SDK CPU execution route'
            row.update(status='passed',repeats=5,npu_task_events=len(tasks),sdk_cpu_routes=0,
                max_abs_error=max_abs,max_relative_error=max_relative,nonidentical_elements=nonidentical,
                minimum_nonzero_reference=minimum_nonzero,nan_inf_and_zero_sign_checked=True)
        except Exception as e:
            row['error']=str(e)[-1600:];(root/'failure.txt').write_text(traceback.format_exc())
        row['wall_s']=time.perf_counter()-start;rows.append(row)
        (a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
    if any(row['status']!='passed' for row in rows):raise SystemExit(1)


if __name__=='__main__':main()
