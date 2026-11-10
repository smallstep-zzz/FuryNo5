"""Bounded public rule-family acceptance; one case failure does not hide peers."""
import argparse,json,time,traceback,os
from pathlib import Path
import torch
from fxbx import GraphFXB
from furiosa.torch.profiler import Profiler
os.environ['FXBX_TRACE_STEPS']='1'

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);torch.manual_seed(43);rows=[]
    cases=[('add',[(2,3,8),(8,)],['bfloat16']*2),
           ('add',[(1,2,3,8),(1,1,3,1)],['bfloat16']*2),
           ('sub',[(2,8),(8,)],['float32']*2),
           ('mul',[(2,3,8),(1,3,1)],['bfloat16','float32']),
           ('neg',[(8,)],['float32']),('relu',[(1,2,3,8)],['bfloat16'])]
    for i,(op,shapes,dtypes) in enumerate(cases):
        root=a.out/str(i);root.mkdir();row={'operation':op,'shapes':shapes,'dtypes':dtypes,'status':'failed'}
        try:
            args=tuple(torch.randn(s,dtype=getattr(torch,d)) for s,d in zip(shapes,dtypes));start=time.perf_counter()
            from tplmachine.execution_plan import export_model
            class Model(torch.nn.Module):
                def forward(self,*values):return getattr(torch,op)(*values)
            export_model(Model().eval(),args,root/'model.fxb',artifact_root=root/'artifacts',compile_workers=1)
            row['compile_s']=time.perf_counter()-start
            with GraphFXB(root/'model.fxb') as runtime:
                with Profiler(str(root/'trace.json')):
                    for n in range(5):
                        values=tuple(v+n*.0625 for v in args);expected=getattr(torch,op)(*values)
                        actual,=runtime.predict(values);torch.testing.assert_close(actual,expected,atol=0,rtol=0)
            events=json.loads((root/'trace.json').read_text())['traceEvents'];tasks=[e for e in events if '::Task::execution_plan::' in e.get('name','')]
            assert tasks,'no correlated NPU task';assert not any('run_by_cpu' in e.get('name','') for e in events)
            row.update(status='passed',bitwise=True,repeats=5,npu_tasks=len(tasks),sdk_cpu_routes=0)
        except Exception as e:
            row.update(error=str(e)[-1000:]);(root/'failure.txt').write_text(traceback.format_exc())
        rows.append(row);(a.out/'summary.json').write_text(json.dumps(rows,indent=2));print(json.dumps(row),flush=True)
if __name__=='__main__':main()
