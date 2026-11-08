"""Drain owned collection, pause at a wave boundary, test new TCL on real RNGD."""
import argparse,math,statistics,time
from pathlib import Path
from tplmachine.io import write_json,read_json,InputError


def adoption(cases):
    # Caller must first pass numerical/trace gates. Estimates never enter here.
    return bool(cases) and all(c['upper_ratio_heuristic']<.95 for c in cases) and all(
        c.get('previous_upper_ratio') is not None and c['previous_upper_ratio']<.95
        and c.get('raw_control_upper_ratio') is not None and c['raw_control_upper_ratio']<.95 for c in cases)


def validate(root,rows=(1,),repeats=512):
    if len(rows)!=1:raise InputError('run each shape in a fresh process to isolate SDK trace clock state')
    import torch,furiosa.torch as ft
    from .official_mlp_kernels import baseline,packed
    from tplmachine.export import normalize_metadata_assertions
    from tplmachine.research.backend import profile_graph
    from furiosa.torch.profiler import Profiler
    from .live_opening_league import bracket_upper
    from fxbex.settings import npu_lock
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False);torch.set_num_threads(1)
    cases=[]
    with npu_lock(),torch.inference_mode():
        for m in rows:
            h,n=128,256;case=root/str(m);case.mkdir();torch.manual_seed(700+m)
            args=tuple(torch.randn(*shape,dtype=torch.bfloat16)*.1 for shape in ((m,h),(n,h),(n,h),(h,n)))
            old=None
            if m==1:
                from .live_opening_league import MlpNpuBackend
                from tplmachine.research.fixtures import load_fixture
                retained=Path('/root/TPLMachine/reports/mlp-egraph-20261108/measurements')
                metas=[read_json(p) for p in (retained/'prepared').glob('*/prepare.json')]
                rows=[read_json(p) for p in (retained/'prepared').glob('*/measurement.json')]
                old=MlpNpuBackend(metas,rows,read_json(retained/'expected_environment.json'))
                chosen=next(v['candidate_id'] for v in metas if v['plan']['pack_gate'] and not v['plan']['partitioned'] and v['plan']['split']==1)
                old.prepare([(chosen,)])
                args=tuple(load_fixture(old.workload['fixture'])['args'])
            x,g,u,d=args
            ref=((torch.nn.functional.silu(x@g.T)*(x@u.T))@d.T).float()
            modules={};proofs={};compile_s={}
            for name,kernel,values in (('baseline',baseline,args),('packed',packed,(x,torch.cat((g,u)),d))):
                begin=time.monotonic();module=ft.TclModule(kernel)
                ep=torch.export.export(module,values,strict=False).run_decompositions();normalize_metadata_assertions(ep)
                runnable=ft.Runnable(ft.compiler.compile(ep)).to('furiosa:0')
                resident=tuple(t.to('furiosa:0') for t in values)
                def call(r=runnable,v=resident):
                    y=r(*v);ft.current_stream(torch.device('furiosa:0')).synchronize()
                    return y[0] if isinstance(y,(tuple,list)) else y
                modules[name]=call;compile_s[name]=time.monotonic()-begin
                folder=case/name;folder.mkdir()
                # Establish resident execution/clock state before official tracing.
                for _ in range(20):call()
                y,events,cov=profile_graph(call,folder,Profiler)
                numeric=torch.allclose(y.cpu().float(),ref,atol=.02,rtol=.02)
                cpu=sum(e.get('name')=='run_by_cpu' for e in events)
                proofs[name]={'numerical':numeric,'coverage':cov,'cpu_routes':cpu}
                write_json(folder/'gate.json',proofs[name])
                if not numeric or cpu or cov['unknown_graphs']:raise RuntimeError('numerical/NPU trace gate rejected '+name+': '+str(proofs[name]))
                for _ in range(20):call()
            if old is not None:
                proofs['previous']=old.audit((chosen,),case/'previous')
                modules['previous']=lambda:old.call((chosen,))
                for _ in range(20):modules['previous']()
                selected,weights=old.instances[chosen]
                if len(selected.programs)!=1:raise RuntimeError('fair raw control requires one program')
                def previous_raw():
                    y=selected.programs[0](old.input,*weights)
                    ft.current_stream(torch.device('furiosa:0')).synchronize()
                    return y[0] if isinstance(y,(tuple,list)) else y
                raw_folder=case/'previous_raw';raw_folder.mkdir()
                for _ in range(20):previous_raw()
                y,events,cov=profile_graph(previous_raw,raw_folder,Profiler)
                proofs['previous_raw']={'numerical':torch.allclose(y.cpu().float(),ref,atol=.02,rtol=.02),
                                        'coverage':cov,'cpu_routes':sum(e.get('name')=='run_by_cpu' for e in events)}
                write_json(raw_folder/'gate.json',proofs['previous_raw'])
                if not proofs['previous_raw']['numerical'] or cov['unknown_graphs'] or proofs['previous_raw']['cpu_routes']:
                    raise RuntimeError('raw control evidence gate rejected')
                modules['previous_raw']=previous_raw
            samples={k:[] for k in modules};ratios=[];previous_ratios=[];raw_ratios=[]
            for i in range(30):
                for name in (list(modules) if i%2 else list(reversed(modules))):
                    begin=time.perf_counter_ns()
                    for _ in range(repeats):modules[name]()
                    samples[name].append((time.perf_counter_ns()-begin)/repeats)
                ratios.append(samples['packed'][-1]/samples['baseline'][-1])
                if old is not None:
                    previous_ratios.append(samples['packed'][-1]/samples['previous'][-1])
                    raw_ratios.append(samples['packed'][-1]/samples['previous_raw'][-1])
            cases.append({'shape':[m,h,n],'mean_ns':{k:statistics.fmean(v) for k,v in samples.items()},
                          'raw_control_upper_ratio':bracket_upper(raw_ratios) if raw_ratios else None,'samples_ns':samples,'repeats_per_block':repeats,'previous_upper_ratio':bracket_upper(previous_ratios) if previous_ratios else None,
                          'upper_ratio_heuristic':bracket_upper(ratios),'proofs':proofs,'compile_load_s':compile_s})
            write_json(root/'progress.json',{'cases':cases});modules.clear()
            if old is not None:old.close()
    result={'status':'passed','cases':cases,'adopt_candidate':adoption(cases),
            'production_modified':False,'scope':'new whole-MLP TCL, not full model or previous Torch artifacts',
            'decision_scope':'candidate only; whole-model acceptance required before production',
            'statistics':'30 alternating blocks of completed calls; heuristic, not formal confidence guarantee'}
    write_json(root/'result.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    p.add_argument('--rows',type=int,choices=(1,16),required=True);p.add_argument('--background-job',required=True);p.add_argument('--background-state',required=True);a=p.parse_args()
    from .runtime import owned_window
    try:
        with owned_window(a.background_job,a.background_state):
            # The active wave has finished. Only now request stop: never interrupt its work.
            write_json(Path(a.background_state).parent/'STOP.json',{'stop':True,'reason':'user requested pause after current wave; real TCL validation'})
            result=validate(a.output,rows=(a.rows,))
        print({'status':result['status'],'adopt_candidate':result['adopt_candidate'],'report':a.output})
    except BaseException as exc:
        write_json(Path(a.output)/'failure.json',{'error':type(exc).__name__,'message':str(exc)[:1600]});raise

if __name__=='__main__':main()
