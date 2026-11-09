"""Public API smoke for stateless regions, each in a fresh process."""
import argparse,subprocess,sys
from pathlib import Path
from ..io import read_json,write_json
from .jobs import wait_process
CASES={'residual_layer_norm':[3,16,16],'residual_gated_mlp':[3,16,32],'attention_qkv':[2,8,16]}

def execute(family,root):
    import torch,tclmachine
    import furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from .npu_lease import npu_lease
    from .region_race import fixture
    from .l2_rules import compare
    from ..evidence import coverage
    torch.set_num_threads(1);args,ref=fixture(family,CASES[family]);trace=root/'trace.json'
    with npu_lease() as lease,torch.inference_mode(),Profiler(str(trace)):
        prepared=tclmachine.prepare_region(family,args)
        try:
            resident=tuple(v.to('furiosa:0') for v in args)
            for _ in range(20):
                y=prepared(*resident);ft.current_stream(torch.device('furiosa:0')).synchronize()
            numeric=compare(y,ref,{'atol':.02,'rtol':.02});report=prepared.report
        finally:prepared.close()
        try:prepared(*resident);raise AssertionError('closed region accepted invocation')
        except RuntimeError:pass
    events=read_json(trace)['traceEvents'];cov=coverage(events,1)
    cpu=sum(any(k in e.get('name','').lower() for k in ('cpu_fallback','run_by_cpu','run_on_cpu')) for e in events)
    r={'status':'passed' if numeric['passed'] and cov['unknown_graphs']==0 and cpu==0 else 'failed','family':family,
       'numerical':numeric,'coverage':cov,'cpu_routes':cpu,'variant':report['variant'],'preparation_attempts':report['preparation_attempts'],
       'npu_admission_wait_s':lease['wait_s'],'repeats':20,'closed_call_rejected':True,'trace':str(trace),'runtime_promotion':False}
    write_json(root/'result.json',r);return r


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--family',choices=list(CASES));p.add_argument('--output',required=True);a=p.parse_args();root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    if a.family:
        try:r=execute(a.family,root)
        except Exception as exc:r={'status':'failed','family':a.family,'error':str(exc)[-1600:]};write_json(root/'result.json',r)
        return 0 if r['status']=='passed' else 1
    rows=[]
    for family in CASES:
        with (root/(family+'.log')).open('w') as log:
            child=subprocess.Popen([sys.executable,'-m','tplmachine.research.region_acceptance','--family',family,'--output',str(root/family)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=wait_process(child,180)
            except TimeoutError:
                import os,signal
                os.killpg(child.pid,signal.SIGKILL);child.wait();code=124
        rows.append(read_json(root/family/'result.json') if (root/family/'result.json').exists() else {'family':family,'status':'failed','returncode':code})
    r={'status':'passed' if all(x['status']=='passed' for x in rows) else 'partial','cases':rows};write_json(root/'result.json',r);return 0 if r['status']=='passed' else 1
if __name__=='__main__':raise SystemExit(main())
