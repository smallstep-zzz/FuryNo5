"""Check two same-geometry LayerNorms keep distinct epsilon through export/reload."""
import argparse
import json
import os
from pathlib import Path
import torch

os.environ['FXBX_TRACE_STEPS'] = '1'
os.environ['FURIOSA_TORCH_PROFILE'] = 'trace'


class TwoEpsilons(torch.nn.Module):
    def forward(self, x, weight, bias):
        return (torch.nn.functional.layer_norm(x, (128,), weight, bias, 1e-5),
                torch.nn.functional.layer_norm(x, (128,), weight, bias, 1e-6))


def main():
    from tplmachine.execution_plan import export_model
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.research.npu_lease import external_owners
    from fxbex.settings import npu_lock, delegate_npu_lock
    from fxbx import GraphFXB
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    root = parser.parse_args().output
    root.mkdir(exist_ok=False)
    rng = torch.Generator().manual_seed(251126)
    weight, bias = (torch.randn(128, generator=rng) for _ in range(2))
    cases = [('near-constant', 1 + torch.randn(32, 128, generator=rng) * 1e-5),
             ('normal', torch.randn(32, 128, generator=rng)), ('zero', torch.zeros(32, 128))]
    model = TwoEpsilons().eval()
    build = export_model(model, (cases[0][1], weight, bias), root / 'two-epsilons.fxbx',
                         artifact_root=root / 'artifacts', preserve_layer_norm=True,
                         ordered_layer_norm=True, compile_workers=2)
    plan = json.loads(Path(build['plan']).read_text())
    report = {'status': 'running', 'scope': 'Tiny whole exported graph, two epsilons; not whole TripoSG',
              'build': build, 'cases': []}
    sdk.config.set_cpu_fallback(False)
    with npu_lock() as lease, delegate_npu_lock(lease), torch.inference_mode():
        assert not external_owners()
        device = torch.device('furiosa:0')
        with GraphFXB(root / 'two-epsilons.fxbx') as runtime:
            for index, (name, x) in enumerate(cases):
                expected = model(x, weight, bias)
                if name == 'near-constant':
                    assert not torch.equal(*expected), 'Fixture cannot detect epsilon conflation'
                resident = tuple(value.to(device) for value in (x, weight, bias))
                sdk.current_stream(device).synchronize()
                trace = root / f'case-{index}.trace.json'
                with Profiler(str(trace)):
                    actual = runtime.predict(resident, output_device='furiosa')
                    sdk.current_stream(device).synchronize()
                assert len(actual) == 2
                assert all(a.device == device and a.shape == e.shape and a.dtype == e.dtype
                           for a, e in zip(actual, expected))
                errors = [int((a.cpu().contiguous().view(torch.int32) != e.contiguous().view(torch.int32)).sum())
                          for a, e in zip(actual, expected)]
                events = json.loads(trace.read_text())['traceEvents']
                coverage = execution_plan_coverage(plan, events)
                cpu = sum(e.get('name') in ('run_by_cpu', 'run_on_cpu', 'cpu_fallback') for e in events)
                passed = (not any(errors) and coverage['npu_confirmed_graphs'] > 0
                          and coverage['unknown_graphs'] == 0 and cpu == 0
                          and sdk.config.get_cpu_fallback() is False)
                report['cases'].append({'name': name, 'bit_mismatches': errors, 'coverage': coverage,
                                        'cpu_routes': cpu, 'passed': passed})
    report['status'] = 'epsilon_transport_npu_passed' if all(c['passed'] for c in report['cases']) else 'failed'
    (root / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'cases': [{k: v for k, v in c.items() if k != 'coverage'} for c in report['cases']]}))
    return 0 if report['status'] == 'epsilon_transport_npu_passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
