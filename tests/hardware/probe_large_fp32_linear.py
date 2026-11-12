"""Validate a tiled FP32 Linear fixture through the native FXB plan."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch


class Projection(torch.nn.Module):
    def forward(self, x, weight, *bias):
        return torch.nn.functional.linear(x, weight, bias[0] if bias else None)


def run(fixture, output, artifact_root=None):
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from fxbx import ExecutionFXB
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.execution_plan import export_model

    torch.set_num_threads(4)
    model = Projection().eval()
    data = torch.load(fixture, weights_only=True, map_location='cpu')
    inputs = (data['x'], data['weight'])
    if data['bias'] is not None:
        inputs += (data['bias'],)
    output.mkdir(parents=True, exist_ok=False)
    target = output/'projection.fxb'
    started = perf_counter()
    result = export_model(model, inputs, target, compile_workers=4,
                          artifact_root=artifact_root or output/'artifacts')
    build_s = perf_counter() - started
    preflight = json.loads(Path(result['preflight']).read_text())
    tiles = preflight['fp32_linears'][0]['tiles']
    plan = json.loads(Path(result['plan']).read_text())
    report = {'input_shape': list(inputs[0].shape), 'weight_shape': list(inputs[1].shape),
              'tiles': tiles, 'build_s': build_s, 'cases': []}
    with ExecutionFXB(target) as runtime, torch.inference_mode():
        assert not get_cpu_fallback()
        for i, x in enumerate((inputs[0], -inputs[0])):
            args = (x, *inputs[1:])
            expected = model(*args)
            for attempt in range(3):
                trace = output/f'case-{i}-{attempt}.trace.json'
                started = perf_counter()
                with Profiler(str(trace)):
                    actual, = runtime.predict(args)
                seconds = perf_counter() - started
                events = json.loads(trace.read_text())['traceEvents']
                coverage = execution_plan_coverage(plan, events)
                cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
                outside = int((~torch.isclose(actual, expected, atol=2e-6, rtol=3e-5)).sum())
                if cpu or outside or not coverage['unknown_graphs']:
                    break
            report['cases'].append({'seconds': seconds, 'outside': outside, 'cpu_routes': cpu,
                                    'max_abs': float((actual - expected).abs().max()),
                                    'trace_attempts': attempt+1, 'coverage': coverage})
    (output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    return not any(r['outside'] or r['cpu_routes'] or r['coverage']['unknown_graphs']
                   for r in report['cases'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--artifact-root', type=Path)
    args = parser.parse_args()
    os.environ.setdefault('FURIOSA_TORCH_PROFILE', 'trace')
    os.environ['FXBX_TRACE_STEPS'] = '1'
    raise SystemExit(0 if run(args.fixture, args.output, args.artifact_root) else 1)
