"""Independently replay off/partial sigmoid-mul-add packages at finite/IEEE inputs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packages', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    import torch
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from fxbex.execution_fxb import ExecutionFXB
    from fxbex.settings import npu_lock, delegate_npu_lock
    torch.set_num_threads(2)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    sdk.config.set_cpu_fallback(False)
    def forbidden(*a, **kw):
        raise AssertionError('Independent consumer compilation is forbidden')
    sdk.compiler.compile = sdk.compiler.compile_raw_dfg = forbidden
    sdk.CompileModule.from_exported = sdk.CompileModule.from_module = forbidden
    args.output.mkdir(exist_ok=False)
    plan = json.loads((args.packages/'off.fxbx.plan/execution-plan.json').read_text())
    shape = plan['tensors'][plan['entries']['forward']['inputs'][0]]['shape']
    size = torch.Size(shape).numel()
    boundary = torch.tensor([-1000., -80., -20., -1., -1e-7, -0., 0., 1e-7, 1., 20., 80.,
                             1000., float('inf'), float('-inf'), float('nan')])
    cases = [torch.linspace(-80, 80, size).reshape(shape),
             boundary.repeat((size+len(boundary)-1)//len(boundary))[:size].reshape(shape)]
    report = {'status': 'running', 'atol': 1e-4, 'rtol': 1e-4, 'variants': {}}
    results = {}
    with npu_lock() as lease, delegate_npu_lock(lease), torch.no_grad():
        for policy in ('off', 'partial'):
            package = args.packages/(policy+'.fxbx')
            with ExecutionFXB(package) as runner:
                checks = []
                results[policy] = []
                for x in cases:
                    expected = x * torch.sigmoid(x) + x
                    actual, = runner.predict((x,))
                    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4, equal_nan=True)
                    zero = expected == 0
                    assert torch.equal(torch.signbit(actual[zero]), torch.signbit(expected[zero]))
                    checks.append({'passed': True, 'zero_signs_match': True,
                                   'nan_count': int(actual.isnan().sum())})
                    results[policy].append(actual.clone())
                trace = args.output/(policy+'.trace.json')
                os.environ['FXBX_TRACE_STEPS'] = '1'
                with Profiler(str(trace)):
                    runner.predict((cases[0],))
                    sdk.current_stream(torch.device('furiosa:0')).synchronize()
                os.environ.pop('FXBX_TRACE_STEPS')
                events = json.loads(trace.read_text())['traceEvents']
                tasks = {e.get('name', '').split('::Task::', 1)[1] for e in events if '::Task::' in e.get('name', '')}
                required = {f'execution_plan::forward::{i}::{s["kernel"]}'
                            for i, s in enumerate(runner.plan['entries']['forward']['steps'])}
                cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
                assert required <= tasks and cpu == 0
                report['variants'][policy] = {'checks': checks, 'npu_steps': len(required),
                    'unknown_steps': len(required-tasks), 'cpu_fallback': cpu,
                    'package_sha256': sha256(package.read_bytes()).hexdigest()}
    for a, b in zip(results['off'], results['partial'], strict=True):
        assert torch.equal(a.isnan(), b.isnan())
        valid = ~a.isnan()
        assert torch.equal(a[valid].view(torch.int32), b[valid].view(torch.int32))
    assert not any(n == 'tplmachine' or n.startswith('tplmachine.') for n in sys.modules)
    report.update(status='passed', finite_outputs_bitwise_equal=True, consumer_compiler_calls=0,
                  producer_imports=[])
    (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
