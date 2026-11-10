"""One tiny captured qualified exp-family graph; no download or whole-model check."""
import argparse
import hashlib
import json
from math import prod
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
    from tplmachine.exp_family import TOLERANCES,SOFTPLUS_USER_ATOL,softplus_gate
    from probe_exp_family import runtime_lease
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--dtype',choices=('bfloat16','float32'))
    parser.add_argument('--operation',choices=('exp','softplus'),default='exp')
    parser.add_argument('--shape',type=int,nargs='+',default=(1,16,64))
    args=parser.parse_args();args.dtype=args.dtype or ('float32' if args.operation=='softplus' else 'bfloat16')
    if args.operation=='softplus' and args.dtype!='float32':parser.error('softplus fixture requires float32')
    if not 1<=len(args.shape)<=5 or any(n<1 for n in args.shape) or not 16<=prod(args.shape)<=65536:
        parser.error('shape must have rank1..5 and 16..65536 elements')
    dtype=getattr(torch,args.dtype)
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);set_cpu_fallback(False)
    sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
    class Unary(torch.nn.Module):
        def forward(self,x):
            return torch.exp(x) if args.operation=='exp' else torch.nn.functional.softplus(x)
    model=Unary().eval()
    value=torch.linspace(-104,90,prod(args.shape)).to(dtype).reshape(args.shape)
    value.flatten()[:6]=torch.tensor([float('nan'),float('inf'),-float('inf'),-0.,0.,-100.],dtype=dtype)
    variants=[value,value.flatten().roll(1).reshape(args.shape),value.flatten().flip(0).reshape(args.shape)]
    with torch.no_grad():references=[model(x) for x in variants]
    mathematical=[model(x.double()).float() for x in variants] if args.operation=='softplus' else None
    started=time.perf_counter()
    package=args.out/(args.operation+'.fxb')
    built=export_model(model,(value,),package,
                       source_metadata={'architecture':type(model).__name__,
                                        'scope':'small captured qualified exp fixture'},
                       artifact_root=args.out/'artifacts',compile_workers=2)
    compile_s=time.perf_counter()-started
    plan=json.loads(Path(built['plan']).read_text())
    rows=[]
    for reload in range(2):
        trace=args.out/f'trace-{reload}.json'
        with runtime_lease() as admission,GraphFXB(package) as runtime,Profiler(str(trace)):
            outputs=[runtime.predict((x,))[0] for x in variants]
        gates=[]
        for i,(output,reference) in enumerate(zip(outputs,references)):
            assert output.dtype==dtype and output.shape==value.shape
            if mathematical is not None:
                gate=softplus_gate(output,reference,mathematical[i]);gates.append(gate)
                assert gate['user_tolerance_passed'],gate
            else:
                torch.testing.assert_close(output,reference,**TOLERANCES[args.dtype],equal_nan=True)
                assert not bool(((reference!=0)&(reference.abs()<torch.finfo(dtype).tiny)&(output==0)).any())
        events=json.loads(trace.read_text())['traceEvents']
        coverage=execution_plan_coverage(plan,events)
        cpu=sum(e.get('name')=='run_by_cpu' for e in events)
        assert coverage['unknown_graphs']==0 and coverage['expected_compute_graphs']>0 and cpu==0
        rows.append({'reload':reload,'calls':3,'coverage':coverage,'cpu_routes':cpu,
                     'device_admission_wait_s':admission['wait_s'],
                     'npu_tasks':sum('::Task' in e.get('name','') for e in events),'trace':str(trace),
                     'softplus_gates':gates})
    assert get_cpu_fallback() is False
    result={'status':'passed','scope':'one small captured exp-family graph; whole models not run',
            'operation':args.operation,
            'dtype':args.dtype,'shape':list(value.shape),'fusion':8,'mesh':'single',
            'fxb':str(package),'fxb_sha256':hashlib.sha256(package.read_bytes()).hexdigest(),
            'compile_package_s':compile_s,'timings':built['timings_s'],'reloads':rows,
            'tolerance':(TOLERANCES[args.dtype]|{'atol':SOFTPLUS_USER_ATOL}
                         if mathematical is not None else TOLERANCES[args.dtype]),'cpu_fallback':False}
    (args.out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
