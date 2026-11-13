"""Export and run one FP32 patch convolution using an isolated weight and frame."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch


class PatchProjection(torch.nn.Module):
    def __init__(self, weight, bias=None):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.bias = None if bias is None else torch.nn.Parameter(bias, requires_grad=False)

    def forward(self, image):
        return torch.nn.functional.conv2d(image, self.weight, self.bias, stride=self.weight.shape[-2:])


def main():
    from fxbx import ExecutionFXB
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.execution_plan import export_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path, help='torch weights-only dictionary with frame, weight and optional bias')
    parser.add_argument('output', type=Path)
    parser.add_argument('--patches', nargs=2, type=int)
    parser.add_argument('--compile-workers', type=int, default=4)
    args = parser.parse_args()
    os.environ['FURIOSA_TORCH_PROFILE'] = 'trace'
    os.environ['FXBX_TRACE_STEPS'] = '1'
    torch.set_num_threads(3)
    args.output.mkdir(parents=True, exist_ok=False)
    fixture = torch.load(args.fixture, map_location='cpu', weights_only=True)
    weight, frame = fixture['weight'], fixture['frame']
    bias = fixture.get('bias')
    alternate = fixture.get('alternate_frame', frame.flip(-1).contiguous())
    if args.patches:
        u, v = args.patches
        h, w = u * weight.size(-2), v * weight.size(-1)
        frame, alternate = (value[:, :, :h, :w].contiguous() for value in (frame, alternate))
    model = PatchProjection(weight, bias).eval()
    fxb = args.output / 'patch.fxb'
    print('building patch projection', list(frame.shape), list(weight.shape), flush=True)
    build = export_model(model, (frame,), fxb, artifact_root=args.output.parent / 'artifacts',
                         compile_workers=args.compile_workers)
    print('compiled', build['regions'], build['unique_kernels'], build['timings_s'], flush=True)
    plan = json.loads(Path(build['plan']).read_text())
    cases = []
    covered = set()
    task_count = cpu_routes = 0
    started = perf_counter()
    weights = {'weight': weight}
    if bias is not None:
        weights['bias'] = bias
    with ExecutionFXB(fxb, weights=weights) as runtime:
        load_s = perf_counter() - started
        assert get_cpu_fallback() is False
        for image in (frame, alternate, -frame):
            expected = model(image)
            started = perf_counter()
            actual, = runtime.predict((image,))
            elapsed = perf_counter() - started
            difference = (actual - expected).abs()
            outside = int((difference > 2e-5 + 3e-5 * expected.abs()).sum())
            cases.append({'seconds': elapsed, 'shape': list(actual.shape), 'dtype': str(actual.dtype),
                          'max_abs': float(difference.max()), 'outside': outside,
                          'finite': bool(torch.isfinite(actual).all())})
        for attempt in range(3):
            trace = args.output / f'trace-{attempt}.json'
            with Profiler(str(trace)):
                runtime.predict((frame,))
            events = json.loads(trace.read_text())['traceEvents']
            cpu_routes += sum('run_by_cpu' in event.get('name', '') for event in events)
            tasks = {event['name'] for event in events if '::Task::execution_plan::' in event.get('name', '')}
            covered.update(tasks)
            task_count += sum(event.get('name') in tasks for event in events)
            coverage = execution_plan_coverage(plan, [{'name': name} for name in covered])
            if cpu_routes or not coverage['unknown_graphs']:
                break
    passed = (not cpu_routes and not coverage['unknown_graphs'] and task_count > 0
              and all(not row['outside'] and row['finite'] for row in cases))
    report = {'passed': passed, 'input_shape': list(frame.shape), 'weight_shape': list(weight.shape),
              'bias': bias is not None,
              'compiled_kernels': build['unique_kernels'], 'build_s': build['timings_s'],
              'load_s': load_s, 'cases': cases, 'npu_tasks': task_count,
              'coverage': coverage, 'cpu_routes': cpu_routes, 'fxb': str(fxb)}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
