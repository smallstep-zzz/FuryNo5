"""One tiny captured BF16 exp graph; no HF download or whole-model check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ['FXBX_TRACE_STEPS']='1'


def main():
    import torch
    import furiosa.torch as sdk
    from furiosa.torch.config import set_cpu_fallback,get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.execution_plan import export_model
    from tplmachine.evidence import execution_plan_coverage
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);set_cpu_fallback(False)
    sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
    class Exp(torch.nn.Module):
        def forward(self,x):return torch.exp(x)
    model=Exp().eval()
    value=torch.linspace(-104,90,1024).to(torch.bfloat16).reshape(1,16,64)
    value.flatten()[:6]=torch.tensor([float('nan'),float('inf'),-float('inf'),-0.,0.,-100.],dtype=torch.bfloat16)
    variants=[value,value.roll(1,-1),value.flip(-1)]
    with torch.no_grad():references=[model(x) for x in variants]
    started=time.perf_counter()
    built=export_model(model,(value,),args.out/'exp.fxb',
                       source_metadata={'architecture':type(model).__name__,
                                        'scope':'small captured BF16 exp fixture'},
                       artifact_root=args.out/'artifacts',compile_workers=2)
    compile_s=time.perf_counter()-started
    plan=json.loads(Path(built['plan']).read_text())
    rows=[]
    for reload in range(2):
        trace=args.out/f'trace-{reload}.json'
        with GraphFXB(args.out/'exp.fxb') as runtime,Profiler(str(trace)):
            outputs=[runtime.predict((x,))[0] for x in variants]
        for output,reference in zip(outputs,references):
            torch.testing.assert_close(output,reference,atol=0,rtol=.01,equal_nan=True)
            assert output.dtype==torch.bfloat16 and output.shape==value.shape
            assert not bool(((reference!=0)&(reference.abs()<torch.finfo(torch.bfloat16).tiny)&(output==0)).any())
        events=json.loads(trace.read_text())['traceEvents']
        coverage=execution_plan_coverage(plan,events)
        cpu=sum(e.get('name')=='run_by_cpu' for e in events)
        assert coverage['unknown_graphs']==0 and coverage['expected_compute_graphs']>0 and cpu==0
        rows.append({'reload':reload,'calls':3,'coverage':coverage,'cpu_routes':cpu,'trace':str(trace)})
    assert get_cpu_fallback() is False
    result={'status':'passed','scope':'one small captured BF16 exp graph; whole models not run',
            'fxb':str(args.out/'exp.fxb'),'fxb_sha256':hashlib.sha256((args.out/'exp.fxb').read_bytes()).hexdigest(),
            'compile_package_s':compile_s,'timings':built['timings_s'],'reloads':rows,
            'tolerance':{'atol':0,'rtol':.01},'cpu_fallback':False}
    (args.out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
