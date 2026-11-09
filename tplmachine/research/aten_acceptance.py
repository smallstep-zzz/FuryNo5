"""Finite static BF16 runtime acceptance; one fresh process per contract."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from ..io import read_json,write_json
from .jobs import wait_process

CASES=('matmul2','bmm','matmul3','linear2','linear3','linear3_bias','linear_bias_rounding')


def execute(name,root):
    import torch,furiosa.torch as ft
    import torch.nn.functional as F
    from furiosa.torch.profiler import Profiler
    from .npu_lease import npu_lease
    import tclmachine
    from ..evidence import coverage
    from .l2_rules import compare
    torch.set_num_threads(1);torch.manual_seed(123)
    t=lambda *s:torch.randn(*s,dtype=torch.bfloat16)
    if name in ('matmul2','bmm','matmul3'):
        args=(t(3,7),t(7,5)) if name=='matmul2' else (t(2,3,7),t(2,7,5))
        ref=(args[0].double()@args[1].double()).to(torch.bfloat16)
    elif name=='linear_bias_rounding':
        args=(torch.full((2,1),32.25,dtype=torch.bfloat16),torch.full((3,1),32.25,dtype=torch.bfloat16),torch.full((3,),-1040.,dtype=torch.bfloat16));ref=torch.full((2,3),.0625,dtype=torch.bfloat16)
    else:
        args=(t(3,7),t(5,7)) if name=='linear2' else (t(2,3,7),t(5,7))
        if name.endswith('bias'):args=(*args,t(5))
        ref=args[0].double()@args[1].double().t()
        if len(args)==3:ref=ref+args[2].double()
        ref=ref.to(torch.bfloat16)
    class Model(torch.nn.Module):
        def forward(self,*v):
            if name=='bmm':return torch.bmm(*v)
            if name.startswith('matmul'):return torch.matmul(*v)
            return F.linear(*v)
    trace=root/'trace.json'
    with npu_lease() as lease,torch.inference_mode(),Profiler(str(trace)):
        start=time.monotonic();prepared=tclmachine.optimize(Model().eval(),example_inputs=args);prepare_s=time.monotonic()-start
        try:
            resident=tuple(x.to('furiosa:0') for x in args)
            for _ in range(30):
                actual=prepared(*resident);ft.current_stream(torch.device('furiosa:0')).synchronize()
            numeric=compare(actual,ref,{'atol':.02,'rtol':.02});report=prepared.report
        finally:prepared.close()
    events=read_json(trace)['traceEvents'];cov=coverage(events,1)
    cpu=sum(any(k in e.get('name','').lower() for k in ('run_by_cpu','run_on_cpu','cpu_fallback')) for e in events)
    result={'status':'passed' if numeric['passed'] and cov['unknown_graphs']==0 and cpu==0 else 'failed',
            'case':name,'numerical':numeric,'coverage':cov,'cpu_routes':cpu,'prepared':report,'prepare_s':prepare_s,
            'npu_admission_wait_s':lease['wait_s'],'repeats':30,'trace':str(trace),'scope':'static initialized dense graph; no full HF model claim'}
    write_json(root/'result.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--case',choices=CASES);a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    if a.case:
        try:r=execute(a.case,root)
        except Exception as exc:
            r={'status':'failed','case':a.case,'error':type(exc).__name__,'message':str(exc)[:1600]};write_json(root/'result.json',r)
        return 0 if r['status']=='passed' else 1
    results=[]
    for name in CASES:
        with (root/(name+'.log')).open('w') as log:
            child=subprocess.Popen([sys.executable,'-m',__name__.replace('__main__','tplmachine.research.aten_acceptance'),'--case',name,'--output',str(root/name)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=wait_process(child,180)
            except TimeoutError:
                import os,signal
                os.killpg(child.pid,signal.SIGKILL);child.wait();code=124
        results.append(read_json(root/name/'result.json') if (root/name/'result.json').exists() else {'case':name,'status':'failed','returncode':code})
    r={'status':'passed' if all(x['status']=='passed' for x in results) else 'partial','cases':results};write_json(root/'result.json',r);print(json.dumps({'status':r['status'],'cases':[(x['case'],x['status']) for x in results]}));return 0 if r['status']=='passed' else 1
if __name__=='__main__':raise SystemExit(main())
