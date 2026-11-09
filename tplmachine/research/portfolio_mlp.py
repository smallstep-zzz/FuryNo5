"""Real RNGD boundary-removal race with a whole-Torch compiler control.

No production changes. Each static case executes in a fresh process; CPU
compilation/tracing and performance windows are separate. No HF weights/LLM.
"""
import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from tplmachine.io import read_json,write_json,file_digest,InputError
def bracket_upper(values):
    if len(values)<8:return float('inf')
    logs=[math.log(v) for v in values]
    return math.exp(statistics.fmean(logs)+2.576*statistics.stdev(logs)/math.sqrt(len(logs)))

CASES=((1,128,256),(16,128,256),(1,1024,4096))


def choose(ratios):
    """Prefer whole official Torch; TCL must beat that stronger control too."""
    if bracket_upper(ratios['torch_joint/split_deferred'])<.95:
        if bracket_upper(ratios['tcl_joint/torch_joint'])<.95:return 'tcl_joint'
        return 'torch_joint'
    if (bracket_upper(ratios['tcl_joint/split_deferred'])<.95
            and bracket_upper(ratios['tcl_joint/torch_joint'])<.95):return 'tcl_joint'
    if bracket_upper(ratios['split_deferred/split_sync'])<.95:return 'split_deferred'
    return 'split_sync'


def signal_check(actual,reference):
    import torch
    a=actual.detach().cpu().double().flatten();r=reference.detach().cpu().double().flatten()
    rms=float(r.square().mean().sqrt())
    if rms<1e-6:raise InputError('degenerate fixture: output signal too small for a meaningful accuracy gate')
    nrmse=float((a-r).square().mean().sqrt())/rms
    denom=float(a.norm()*r.norm());cos=float((a*r).sum())/denom if denom else 0.
    return {'reference_rms':rms,'normalized_rmse':nrmse,'cosine':cos,
            'passed':math.isfinite(nrmse) and math.isfinite(cos) and nrmse<=.02 and cos>=.999}


def measure(case,output):
    import torch,furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from tplmachine.export import normalize_metadata_assertions
    from tplmachine.research.backend import profile_graph
    from tplmachine.research.l2_rules import oracle,compare
    from tplmachine.research.fixtures import tensor_digest
    from tplmachine.torch_backend import environment
    from tplmachine.io import digest
    from .npu_lease import npu_lease
    from tplmachine.mlp_regions import pair
    m,h,n=case if isinstance(case,tuple) else CASES[case];root=Path(output);root.mkdir(parents=True,exist_ok=False)
    ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False);torch.set_num_threads(1)
    torch.manual_seed(1234+(case if isinstance(case,int) else int(digest(list(case))[:7],16)))
    x=torch.randn(m,h,dtype=torch.bfloat16)
    original=[tuple(torch.randn(*s,dtype=torch.bfloat16)/math.sqrt(s[1]) for s in ((n,h),(n,h),(h,n))) for _ in range(2)]
    packed=[(torch.cat((g,u)),d) for g,u,d in original]
    cpu=(x,*packed[0],*packed[1]);contract={'family':'gated_mlp','attributes':{'rows':m,'hidden':h,'intermediate':n}}
    ref=oracle(contract,(x,*original[0]))[0];ref=oracle(contract,(ref,*original[1]))[0]
    from tplmachine.region_templates import packed_mlp_region
    single=packed_mlp_region(h,n,blocks=1);joint_module=packed_mlp_region(h,n,blocks=2)
    programs={};compile_times={}
    write_json(root/'phase.json',{'phase':'CPU_compile'})
    # No NPU is allocated while the three CPU-only compiler jobs run.
    for name,module,args in (('single',single,cpu[:3]),('torch_joint',joint_module,cpu),('tcl_joint',ft.TclModule(pair),cpu)):
        begin=time.monotonic();ep=torch.export.export(module.eval(),args,strict=False).run_decompositions();normalize_metadata_assertions(ep)
        compiled=ft.compiler.compile(ep);programs[name]=compiled
        (root/(name+'.runnable')).write_bytes(bytes(compiled.serialize()))
        compile_times[name]=time.monotonic()-begin
    write_json(root/'phase.json',{'phase':'NPU_admission_wait'})
    with npu_lease() as lease,torch.inference_mode():
        write_json(root/'phase.json',{'phase':'NPU_validation'})
        resident=tuple(v.to('furiosa:0') for v in cpu)
        runners={k:ft.Runnable(v).to('furiosa:0') for k,v in programs.items()}
        def sync():ft.current_stream(torch.device('furiosa:0')).synchronize()
        def invoke(name,*values):
            y=runners[name](*values)
            return y[0] if isinstance(y,(tuple,list)) else y
        def split(synchronize):
            y=invoke('single',*resident[:3])
            if synchronize:sync()
            z=invoke('single',y,*resident[3:]);sync();return z
        def joint(name):
            y=invoke(name,*resident);sync();return y
        variants={'split_sync':lambda:split(True),'split_deferred':lambda:split(False),
                  'torch_joint':lambda:joint('torch_joint'),'tcl_joint':lambda:joint('tcl_joint')}
        proofs={}
        for name,call in variants.items():
            for _ in range(20):call()
            value=call();numeric=compare(value,ref,{'atol':.02,'rtol':.02});signal=signal_check(value,ref)
            numeric.update(signal_quality=signal);numeric['passed']=numeric['passed'] and signal['passed']
            if not numeric['passed']:raise InputError('numerical rejection '+name+str(numeric))
            stage_proofs=[]
            if name.startswith('split'):
                first=invoke('single',*resident[:3]);sync()
                stage_calls=[lambda:invoke('single',*resident[:3]),lambda:invoke('single',first,*resident[3:])]
            else:stage_calls=[call]
            for i,stage in enumerate(stage_calls):
                folder=root/'trace'/name/str(i);folder.mkdir(parents=True)
                def complete(stage=stage):
                    y=stage();sync();return y
                _,events,cov=profile_graph(complete,folder,Profiler)
                cpu_routes=sum(e.get('name')=='run_by_cpu' for e in events)
                stage_proofs.append({'coverage':cov,'cpu_routes':cpu_routes})
                if cov['unknown_graphs'] or cpu_routes:raise InputError('NPU trace rejection '+name+str(stage_proofs))
            proofs[name]={'numerical':numeric,'stages':stage_proofs}
            write_json(root/'gates.json',proofs)
        for call in variants.values():
            for _ in range(20):call()
        write_json(root/'phase.json',{'phase':'NPU_measurement'})
        samples={k:[] for k in variants};pairs=('torch_joint/split_deferred','tcl_joint/split_deferred','tcl_joint/torch_joint','split_deferred/split_sync')
        ratios={k:[] for k in pairs};repeats=256
        for block in range(30):
            names=list(variants);shift=block%len(names);names=names[shift:]+names[:shift]
            if block%2:names.reverse()
            for name in names:
                begin=time.perf_counter_ns()
                for _ in range(repeats):variants[name]()
                samples[name].append((time.perf_counter_ns()-begin)/repeats)
            for key in pairs:
                a,b=key.split('/');ratios[key].append(samples[a][-1]/samples[b][-1])
        means={k:statistics.fmean(v) for k,v in samples.items()};selected=choose(ratios)
        observed=environment();observed['measurement_scope']='resident_inputs_to_completed_resident_outputs'
        observed['measurement_protocol_version']='boundary-pair-b30-r256-v1'
        result={'status':'passed','shape':[m,h,n],'blocks':2,'independent_weights':True,
            'environment':observed,'fixture_sha256':digest([tensor_digest(v) for v in cpu]),
            'kernel_source_sha256':file_digest(Path(__file__).parents[1]/'mlp_regions.py'),
            'mean_ns':means,'samples_ns':samples,'upper_ratios':{k:bracket_upper(v) for k,v in ratios.items()},
            'selected':selected,'reduction_vs_split_sync':1-means[selected]/means['split_sync'],
            'reduction_vs_split_deferred':1-means[selected]/means['split_deferred'],
            'npu_admission_wait_s':lease['wait_s'],'compile_s':compile_times,'proofs':proofs,'repeats_per_block':repeats,'blocks_measured':30,
            'runtime_promotion':False,'model_scope':'synthetic complete two-block BF16 MLP; not full Qwen/SDXL',
            'timing_scope':'same resident inputs to completed resident output; host+NPU; no profile/compile/preparation',
            'decision':'experimental region candidate only; full-model and memory admission still required',
            'statistics':'log-ratio upper screen; not a formal sequential confidence guarantee'}
        write_json(root/'result.json',result);write_json(root/'phase.json',{'phase':'completed','status':result['status']});return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',type=int,choices=range(len(CASES)));p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.output)
    try:
        if a.case is not None:
            r=measure(a.case,root);print({k:r[k] for k in ('status','shape','mean_ns','selected','reduction_vs_split_deferred')});return 0
        root.mkdir(parents=True,exist_ok=False);cases=[]
        for i in range(len(CASES)):
            child=root/str(i)
            code=subprocess.call([sys.executable,'-m','tplmachine.research.portfolio_mlp','--case',str(i),'--output',str(child)])
            cases.append(read_json(child/'result.json') if code==0 else {'status':'failed','case':i,'failure':str(child/'failure.json')})
        result={'status':'passed' if all(c['status']=='passed' for c in cases) else 'partial','cases':cases,'runtime_promotion':False}
        write_json(root/'result.json',result);return 0 if result['status']=='passed' else 2
    except Exception as exc:
        write_json(root/'failure.json',{'error':type(exc).__name__,'message':str(exc)[:2000]});raise

if __name__=='__main__':raise SystemExit(main())
