"""Native-precision whole graph check; no fallback or reduction-of-precision rescue."""
import json, math, statistics, sys, time, traceback
from pathlib import Path
from ..io import read_json, write_json, InputError


def run(root):
    import torch
    import furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import npu_lock
    from ..evidence import coverage
    from .collection_policy import POLICY, statistics_for
    root=Path(root)
    stages={k:'not_attempted' for k in ('NPU_WHOLE_MODEL_COMPILED','NPU_WHOLE_MODEL_EXECUTED','NPU_WHOLE_MODEL_VALIDATED')}
    report={'stages':stages,'native_precision_preserved':True,'npu_peak_bytes':None,
            'state_generation_validation':'not_established; exported stateless forward only',
            'memory_peak_verification':'unknown; admission estimate is not measured HBM'}
    phase='export_load'
    try:
        torch.set_num_threads(1);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False)
        if ft.config.get_cpu_fallback():raise InputError('cannot disable CPU fallback')
        data=torch.load(root/'fixture.pt',map_location='cpu',weights_only=True)
        size=sum(t.numel()*t.element_size() for t in data['args'])
        if size+3*1024**3>10_000_000_000:raise InputError('whole graph 10GB memory admission estimate exceeded')
        model=torch.export.load(root/'model.pt2')
        phase='compile';begin=time.monotonic()
        compiler=ft.compiler.compile(model,ft.config.CompilerConfig(tactic_hint=ft.config.TacticHintConfig.ForVisionModel))
        report['compile_s']=time.monotonic()-begin;stages['NPU_WHOLE_MODEL_COMPILED']='passed'
        (root/'model.runnable').write_bytes(bytes(compiler.serialize()))
        phase='runtime_prepare'
        with npu_lock(),torch.inference_mode():
            stream=ft.current_stream(torch.device('furiosa:0'))
            begin=time.monotonic();args=[a.to('furiosa:0') for a in data['args']];stream.synchronize()
            report['h2d_s']=time.monotonic()-begin
            begin=time.monotonic();runnable=ft.Runnable(ft.ir.Runnable.deserialize((root/'model.runnable').read_bytes())).to('furiosa:0');stream.synchronize()
            report['load_s']=time.monotonic()-begin
            def execute():
                value=runnable(*args);stream.synchronize();return value
            phase='trace_execution';trace=root/'npu_trace.json'
            with Profiler(str(trace)):actual=execute()
            events=read_json(trace).get('traceEvents',[]);cov=coverage(events,1)
            cpu=sum(e.get('name')=='run_by_cpu' for e in events)
            report.update(coverage=cov,cpu_routes=cpu,trace=str(trace),npu_tasks=cov['npu_tasks'])
            if cpu or cov['unknown_graphs'] or not cov['npu_tasks']:raise InputError('whole execution trace/fallback gate failed')
            stages['NPU_WHOLE_MODEL_EXECUTED']='passed'
            phase='numerical';values=list(actual) if isinstance(actual,(tuple,list)) else [actual]
            if len(values)!=len(data['reference']):raise InputError('whole output arity mismatch')
            checks=[]
            for got,ref in zip(values,data['reference']):
                got=got.cpu();tol=.02 if ref.dtype in (torch.bfloat16,torch.float16) else 1e-4
                ok=got.shape==ref.shape and got.dtype==ref.dtype and (bool(torch.allclose(got.float(),ref.float(),atol=tol,rtol=tol)) if ref.is_floating_point() else bool(torch.equal(got,ref)))
                checks.append({'shape':list(ref.shape),'dtype':str(ref.dtype),'actual_dtype':str(got.dtype),'passed':ok,'atol':tol,'rtol':tol})
            report['numerical_checks']=checks
            if not all(c['passed'] for c in checks):raise InputError('whole native-precision numerical mismatch')
            stages['NPU_WHOLE_MODEL_VALIDATED']='passed'
            phase='warmup_and_benchmark'
            for _ in range(10):execute()
            pilot=[]
            for _ in range(5):
                begin=time.perf_counter_ns();execute();pilot.append(time.perf_counter_ns()-begin)
            repeat=max(1,min(1024,math.ceil(20_000_000/max(1,statistics.median(pilot)))))
            blocks=[]
            for index in range(60):
                start=time.perf_counter_ns()
                for _ in range(repeat):execute()
                elapsed=time.perf_counter_ns()-start
                blocks.append({'elapsed_ns':elapsed,'execution_count':repeat,'normalized_mean_ns':elapsed/repeat})
                if len(blocks)>=30 and len(blocks)%10==0:
                    stats=statistics_for(blocks)
                    if stats['relative_mean_error_estimate']<=.03 and stats['relative_half_drift']<=.10:break
            stats=statistics_for(blocks)
            report.update(blocks=blocks,timing_statistics=stats,
                          duration_mean_ns=sum(b['elapsed_ns'] for b in blocks)/sum(b['execution_count'] for b in blocks),
                          measurement_contract='resident inputs to completed resident outputs; host dispatch included; compile/load/transfers/trace excluded')
            report['benchmark_status']='measured' if stats['relative_mean_error_estimate']<=.03 and stats['relative_half_drift']<=.10 else 'unstable'
    except Exception as exc:
        report.update(failed_phase=phase,error=type(exc).__name__,reason=str(exc)[:1800],traceback=traceback.format_exc()[-4000:])
    write_json(root/'npu_validation.json',report)
    return 0 if stages['NPU_WHOLE_MODEL_VALIDATED']=='passed' else 2


if __name__=='__main__':raise SystemExit(run(Path(sys.argv[1])))
