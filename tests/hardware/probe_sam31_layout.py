"""Verify static layout regions of SAM 3.1 on RNGD."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch


class Position(torch.nn.Module):
    def forward(self, pos):
        value = pos[:, 1:, :].reshape(1, 24, 24, -1).permute(0, 3, 1, 2)
        return value.tile((1, 1, 4, 4))[:, :, :72, :72].permute(0, 2, 3, 1).contiguous()


class QKV(torch.nn.Module):
    def forward(self, x):
        return tuple(t.contiguous() for t in x.permute(2, 0, 3, 1, 4).unbind(0))


class Features(torch.nn.Module):
    def forward(self, x):
        return x.permute(0, 3, 1, 2).contiguous()


class Windows(torch.nn.Module):
    def __init__(self, merge):
        super().__init__()
        self.merge = merge

    def forward(self, x):
        if self.merge:
            return x.reshape(1, 3, 3, 24, 24, 1024).permute(0, 1, 3, 2, 4, 5).reshape(1, 72, 72, 1024)
        return x.reshape(1, 3, 24, 3, 24, 1024).permute(0, 1, 3, 2, 4, 5).reshape(9, 24, 24, 1024)


class AttentionOutput(torch.nn.Module):
    def forward(self, x):
        batch, _, height, width, _ = x.shape
        return x.permute(0, 2, 3, 1, 4).reshape(batch, height, width, 1024)


def main():
    from fxbx import ExecutionFXB
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.execution_plan import export_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('case', choices=('position', 'qkv-576', 'qkv-5184', 'features',
                                         'window-split', 'window-merge', 'attn-576', 'attn-5184'))
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--prepare-only', action='store_true')
    phase.add_argument('--run-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(3)
    os.environ['FURIOSA_TORCH_PROFILE'] = 'trace'
    os.environ['FXBX_TRACE_STEPS'] = '1'
    directory = args.output / args.case
    package = directory / 'feature.fxb'
    if args.case == 'position':
        model = Position()
        value = torch.load(args.fixtures/'position.pt', weights_only=True)['pos']
    elif args.case in ('features', 'window-split', 'window-merge'):
        value = torch.load(args.fixtures/'features.pt', weights_only=True, mmap=True)
        if args.case == 'features':
            model = Features()
        else:
            model = Windows(merge=args.case == 'window-merge')
            if model.merge:
                value = Windows(merge=False)(value)
    else:
        tokens = args.case.split('-')[1]
        value = torch.load(args.fixtures/f'qkv-{tokens}.pt', weights_only=True, mmap=True)
        if args.case.startswith('qkv-'):
            model = QKV()
        else:
            model = AttentionOutput()
            side = 24 if tokens == '576' else 72
            value = value[:, :, 2].permute(0, 2, 1, 3).contiguous().reshape(-1, 16, side, side, 64)
    if not args.run_only:
        directory.mkdir(parents=True, exist_ok=False)
        report = export_model(model, (value,), package, artifact_root=args.output/'artifacts',
                              compile_workers=2, preserve_layer_norm=True)
        print(args.case, report['regions'], report['unique_kernels'], report['timings_s'], flush=True)
    if args.prepare_only:
        return
    plan = json.loads((directory/'feature.fxb.plan'/'execution-plan.json').read_text())
    rows = []
    tasks = []
    cpu = 0
    with ExecutionFXB(package) as runtime:
        assert get_cpu_fallback() is False
        for input_value in (value, -value):
            wanted = model(input_value)
            wanted = (wanted,) if isinstance(wanted, torch.Tensor) else wanted
            started = perf_counter()
            actual = runtime.predict((input_value,))
            elapsed = perf_counter() - started
            assert len(actual) == len(wanted)
            mismatches = []
            for result, expected in zip(actual, wanted):
                assert result.dtype == expected.dtype and result.shape == expected.shape
                mismatches.append(int((result.view(torch.int32) != expected.view(torch.int32)).sum()))
            rows.append({'mismatches': mismatches, 'seconds': elapsed})
        for attempt in range(3):
            trace = directory/f'trace-{attempt}.json'
            with Profiler(str(trace)):
                runtime.predict((value,))
            events = json.loads(trace.read_text())['traceEvents']
            cpu += sum(event.get('name') == 'run_by_cpu' for event in events)
            tasks.extend({'name': event['name']} for event in events
                         if '::Task::execution_plan::' in event.get('name', ''))
            coverage = execution_plan_coverage(plan, tasks)
            if not coverage['unknown_graphs'] or cpu:
                break
    report = {'case': args.case, 'shape': list(value.shape), 'calls': rows,
              'coverage': coverage, 'cpu_routes': cpu, 'tasks': len(tasks)}
    (directory/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    if not tasks or coverage['unknown_graphs'] or cpu or any(any(row['mismatches']) for row in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
