"""Compile/reload one generic FP32 scalar operation and retain official evidence."""
import argparse
import gc
import json
from pathlib import Path
from time import perf_counter, sleep
import traceback


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--operation',choices=('mul','div'),default='div')
    args=cli.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    report={'status':'preparing','operation':args.operation,'first_excluded':True}
    def save():
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    try:
        import torch
        import furiosa.torch as sdk
        from furiosa.torch.profiler import Profiler
        from fxbex.settings import npu_lock,delegate_npu_lock
        from fxbex.replay import replay
        from tplmachine.coarse_scalars import lower_coarse_scalar_pointwise
        from tplmachine.evidence import coverage
        from tplmachine.fxb_export.capture import capture
        from tplmachine.research.npu_lease import external_owners

        torch.set_num_threads(2);sdk.config.set_cpu_fallback(False)
        sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
        operation=getattr(torch.ops.aten,args.operation).Tensor
        def tensor(value):
            if isinstance(value,(tuple,list)):
                if len(value)!=1:raise ValueError('Expected one output')
                return value[0]
            return value
        class Model(torch.nn.Module):
            def forward(self,x,scalar):return operation(x,scalar)

        x=torch.randn((1,2,8400),generator=torch.Generator().manual_seed(20261126))
        x.reshape(-1)[:4]=torch.tensor([-0.,0.,-1.,1.])
        scalar=torch.full((1,1,1),2.)
        original=torch.export.export(Model(),(x,scalar),strict=False)
        prepared,changes=lower_coarse_scalar_pointwise(original,(x,scalar),{})
        if len(changes)!=1 or changes[0]['operation']!=args.operation:raise ValueError('Replacement not applied')
        torch.export.save(prepared,args.output/'prepared.pt2')
        config=sdk.config.CompilerConfig(implicit_type_casting=False,implicit_type_casting_all_activation=False)
        started=perf_counter()
        with capture(args.output/'capture') as captured:
            module=sdk.CompileModule.from_exported(prepared,compiler_config=config)
        report.update(compile_s=perf_counter()-started,compiler_calls=captured.compile_calls,changes=changes)
        del module;gc.collect()
        with replay(args.output/'capture',guard_native=True) as replayed:
            module=sdk.CompileModule.from_exported(torch.export.load(args.output/'prepared.pt2'),compiler_config=config)
        if replayed.replay_hits!=1 or replayed.compile_calls:raise ValueError('Exact replay failed')
        report['replay_hits']=replayed.replay_hits;save()
        with npu_lock() as lease,delegate_npu_lock(lease):
            if external_owners():raise BlockingIOError('NPU is occupied')
            try:
                module.to('furiosa:0');resident=x.to('furiosa:0');checks={}
                for value in (2.,-2.,.125,0.):
                    scale=torch.full_like(scalar,value)
                    actual=tensor(module(resident,scale.to('furiosa:0'))).cpu()
                    expected=operation(x,scale)
                    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6,equal_nan=True)
                    finite=torch.isfinite(expected)
                    checks[str(value)]=float((actual[finite]-expected[finite]).abs().max()) if finite.any() else 0.
                    zeros=expected==0
                    if not torch.equal(torch.signbit(actual[zeros]),torch.signbit(expected[zeros])):
                        raise AssertionError('Signed zero differs')
                trace=args.output/'trace.json'
                with Profiler(str(trace)):
                    sleep(.08)
                    tensor(module(resident,scalar.to('furiosa:0'))).cpu()
                    sdk.current_stream(torch.device('furiosa:0')).synchronize();sleep(.03)
                events=json.loads(trace.read_text())['traceEvents'];cov=coverage(events,1)
                cpu=sum(e.get('name')=='run_by_cpu' for e in events)
                if not cov['npu_tasks'] or cov['unknown_graphs'] or cpu:raise ValueError('Official trace not accepted')
                report.update(status='passed',max_abs=checks,coverage=cov,cpu_fallback=cpu,
                              consumer_compile_calls=replayed.compile_calls)
            finally:
                module=resident=actual=None;gc.collect()
        save();print(json.dumps(report))
    except BaseException as error:
        report.update(status='failed',error_type=type(error).__name__,error=str(error)[-2000:]);save()
        (args.output/'failure.log').write_text(traceback.format_exc());raise


if __name__=='__main__':main()
