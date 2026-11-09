"""Finite typed region competition with independent rounding-aware CPU oracles."""
import argparse,json,math,statistics,subprocess,sys,time
from pathlib import Path
from ..io import read_json,write_json,digest,file_digest,InputError
from ..region_families import FAMILIES,build,contract,compile_region,admit_shape
from .portfolio_mlp import signal_check,bracket_upper


def fixture(family,shape,eps=1e-5):
    admit_shape(family,shape)
    import torch
    torch.manual_seed(713);m,h,n=shape;t=lambda *s:torch.randn(*s,dtype=torch.bfloat16)
    if family=='residual_layer_norm':
        args=(t(m,h),t(m,h),t(h),t(h));z=(args[0]+args[1]).double();d=z-z.mean(-1,keepdim=True)
        ref=(d*torch.rsqrt((d*d).mean(-1,keepdim=True)+eps)*args[2].double()+args[3].double()).to(torch.bfloat16)
    elif family=='residual_gated_mlp':
        args=(t(m,h),t(2*n,h)/math.sqrt(h),t(h,n)/math.sqrt(n),t(m,h))
        x,gu,down,r=args;g=(x.double()@gu[:n].double().t()).to(torch.bfloat16);u=(x.double()@gu[n:].double().t()).to(torch.bfloat16)
        act=(g.double()*torch.sigmoid(g.double())).to(torch.bfloat16);product=(act.double()*u.double()).to(torch.bfloat16)
        ref=(product.double()@down.double().t()).to(torch.bfloat16)+r
    else:
        if family!='attention_qkv':raise InputError('unknown region family')
        args=(t(m,h,n),t(m,n,h),t(m,h,n));q,kt,v=args
        logits=(q.double()@kt.double()).to(torch.bfloat16).double()/math.sqrt(n)
        p=torch.softmax(logits,-1).to(torch.bfloat16);ref=(p.double()@v.double()).to(torch.bfloat16)
    return args,ref


def run(family,shape,root,*,isolated=False,eps=1e-5):
    import torch,furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from .npu_lease import npu_lease
    from ..evidence import coverage
    from .l2_rules import compare
    from .fixtures import tensor_digest
    from .portfolio_binding import observed_environment
    root=Path(root);root.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False)
    args,ref=fixture(family,shape,eps);c=contract(family,args,eps)
    programs={};failures=[];compile_s={}
    write_json(root/'phase.json',{'phase':'CPU_compile'})
    for variant in FAMILIES[family]:
        try:
            start=time.monotonic();program,_=compile_region(family,args,variant,eps=eps);compile_s[variant]=time.monotonic()-start
            (root/(variant+'.runnable')).write_bytes(bytes(program.serialize()));programs[variant]=program
        except Exception as exc:
            message=str(exc);(root/(variant+'-compile-error.txt')).write_text(message)
            failures.append({'variant':variant,'stage':'compile','error':(message.split('compile error:')[-1][:700]+' ... '+message[-500:]),'log':str(root/(variant+'-compile-error.txt'))})
    proofs={};runners={};samples={}
    write_json(root/'phase.json',{'phase':'NPU_admission_wait'})
    with npu_lease() as lease,torch.inference_mode():
        write_json(root/'phase.json',{'phase':'NPU_validation'})
        resident=tuple(v.to('furiosa:0') for v in args);sync=lambda:ft.current_stream(torch.device('furiosa:0')).synchronize()
        def call(runner):
            value=runner(*resident);sync();return value[0] if isinstance(value,(tuple,list)) else value
        for name,program in programs.items():
            gate={}
            try:
                trace=root/(name+'-trace.json')
                with Profiler(str(trace)):
                    runner=ft.Runnable(program).to('furiosa:0')
                    for _ in range(30):actual=call(runner)
                    numerical=compare(actual,ref,{'atol':.02,'rtol':.02});signal=signal_check(actual,ref)
                events=read_json(trace)['traceEvents'];cov=coverage(events,1)
                cpu=sum(any(k in e.get('name','').lower() for k in ('run_by_cpu','run_on_cpu','cpu_fallback')) for e in events)
                gate={'numerical':numerical,'signal':signal,'coverage':cov,'cpu_routes':cpu,'trace':str(trace)}
                if not numerical['passed'] or not signal['passed'] or cov['unknown_graphs'] or cpu:raise InputError('numerical/signal/trace gate failed')
                proofs[name]={'numerical':numerical,'signal':signal,'stages':[{'coverage':cov,'cpu_routes':cpu}]}
                runners[name]=runner;samples[name]=[]
            except Exception as exc:failures.append({'variant':name,'stage':'execution_evidence','error':str(exc)[:1200],**gate})
        names=list(runners)
        write_json(root/'phase.json',{'phase':'NPU_measurement'})
        for block in range(30):
            order=names[block%len(names):]+names[:block%len(names)] if names else []
            for name in order:
                start=time.monotonic_ns()
                for _ in range(128):call(runners[name])
                samples[name].append((time.monotonic_ns()-start)/128)
        runners.clear()
    means={k:statistics.fmean(v) for k,v in samples.items()};baseline='official' if 'official' in means else next(iter(means),None)
    chosen=baseline
    if isolated and baseline:
        for name in sorted(means,key=means.get):
            if bracket_upper([a/b for a,b in zip(samples[name],samples[baseline])])<.95:chosen=name;break
    env=observed_environment('region-race-b30-v1')
    result={'schema':'tclmachine.region-race.v1','status':'passed' if chosen else 'failed','family':family,'shape':list(shape),'eps':eps,
            'npu_admission_wait_s':lease['wait_s'],'selected':chosen,'baseline':baseline,'baseline_compile_available':'official' in means,'environment':env,
            'proofs':proofs,'failures':failures,'mean_ns':means,'samples_ns':samples,'compile_s':compile_s,
            'artifacts':{name:name+'.runnable' for name in proofs},'runtime_input_specs':c['inputs'],
            'fixture_sha256':digest([tensor_digest(v) for v in args]),'contract':c,
            'isolation':'corpus paused at completed wave' if isolated else 'shared host exploratory; baseline retained',
            'runtime_promotion':False,'full_model_validation':'not_run','timing_scope':'resident input through completed resident output; profile/compile/load/wait excluded',
            'scope':'static closed region only; no mask/dropout/cache/dynamic shape'}
    write_json(root/'result.json',result);write_json(root/'phase.json',{'phase':'completed','status':result['status']});return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--family',choices=list(FAMILIES),required=True);p.add_argument('--shape',type=int,nargs=3,required=True);p.add_argument('--output',required=True);p.add_argument('--isolated',action='store_true');a=p.parse_args()
    r=run(a.family,a.shape,a.output,isolated=a.isolated);print(json.dumps({'status':r['status'],'selected':r['selected'],'failures':r['failures']}));return 0 if r['status']=='passed' else 1
if __name__=='__main__':raise SystemExit(main())
