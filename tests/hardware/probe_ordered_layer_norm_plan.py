"""Compile and replay a resident residual-add / ordered LayerNorm / BF16 cast plan."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from probe_sam_fp32_norm_reference import bit_delta
from tplmachine.research.ordered_layer_norm_plan import (
    build_ordered_layer_norm_plan, compile_ordered_layer_norm_plan,
)


def arguments(path, rows, *, surrounding):
    data = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    x, weight, bias = (data[key] for key in ('x', 'weight', 'bias'))
    if rows:
        x = x.reshape(-1, x.shape[-1])[:rows]
    x = x.contiguous()
    args = x, weight.contiguous(), bias.contiguous()
    return (*args, torch.full_like(x, 1 / 128)) if surrounding else args


def prepare(output, fixture, rows, *, surrounding):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan

    output.mkdir(parents=True, exist_ok=True)
    if (output / 'ordered.fxb').exists() or (output / 'plan.json').exists():
        raise FileExistsError('ordered LayerNorm package already exists')
    started = perf_counter()
    x, *_ = arguments(fixture, rows, surrounding=False)
    candidate = build_ordered_layer_norm_plan(tuple(x.shape), surrounding=surrounding)
    plan = compile_ordered_layer_norm_plan(candidate, artifact_root=output / 'artifacts')
    export_execution_plan(plan, output / 'ordered.fxb')
    (output / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    print(json.dumps({'status': 'packaged_not_executed', 'shape': list(x.shape), 'steps': len(candidate.steps),
                      'unique_edfs': len(candidate.kernels), 'compile_package_s': perf_counter() - started}))


class ResidualNorm(torch.nn.Module):
    def forward(self, x, weight, bias, residual):
        y, mean, rstd = torch.native_layer_norm(x + residual, (x.shape[-1],), weight, bias, 1e-5)
        return y, mean, rstd, y.bfloat16()


def prepare_exported(output, fixture, rows, artifact_root):
    from tplmachine.execution_plan import export_model

    output.mkdir(parents=True, exist_ok=True)
    args = arguments(fixture, rows, surrounding=True)
    report = export_model(ResidualNorm().eval(), args, output/'ordered.fxb', artifact_root=artifact_root,
                          preserve_layer_norm=True, ordered_layer_norm=True, compile_workers=1)
    (output/'plan.json').write_bytes(Path(report['plan']).read_bytes())
    print(json.dumps({key: report[key] for key in ('regions', 'unique_kernels', 'execution_steps', 'timings_s')}))


@torch.inference_mode()
def run(output, fixtures, rows):
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.evidence import execution_plan_coverage

    plan = json.loads((output / 'plan.json').read_text())
    surrounding = 'residual' in plan['entries']['forward']['inputs']
    results = []
    with GraphFXB(output / 'ordered.fxb') as runtime:
        for index, fixture in enumerate(fixtures):
            args = arguments(fixture, rows, surrounding=surrounding)
            x, weight, bias = args[:3]
            expected_input = x + args[3] if surrounding else x
            y, mean, rstd = torch.native_layer_norm(expected_input, (x.shape[-1],), weight, bias, 1e-5)
            device = torch.device('furiosa:0')
            resident = tuple(value.to(device) for value in args)
            sdk.current_stream(device).synchronize()
            for attempt in range(5):
                trace = output / f'case-{index:03d}-{attempt}.trace.json'
                with Profiler(str(trace)):
                    started = perf_counter()
                    result = runtime.predict(resident, output_device='furiosa')
                    wall = perf_counter() - started
                events = json.loads(trace.read_text())['traceEvents']
                coverage = execution_plan_coverage(plan, events)
                names = [e.get('name', '') for e in events]
                cpu = sum(n in ('run_by_cpu', 'run_on_cpu', 'cpu_fallback') for n in names)
                transfers = sum('::d2h' in n.lower() or '::h2d' in n.lower() for n in names)
                if cpu or transfers or not coverage['unknown_graphs']:
                    break
            reference = (y, mean, rstd, y.bfloat16()) if surrounding else (y, mean, rstd)
            if len(result) != len(reference) or any(value.device != device for value in result):
                raise ValueError('ordered plan did not return the expected resident outputs')
            comparisons = {}
            for name, actual, want in zip(('y', 'mean', 'rstd', 'bf16'), result, reference):
                if actual.shape != want.shape or actual.dtype != want.dtype:
                    raise ValueError(f'{name} differs from its native tensor contract')
                comparisons[name] = bit_delta(actual.cpu(), want)
            mismatches = {name: count for name, (count, _) in comparisons.items()}
            row = {'fixture': str(fixture), 'bit_mismatches': mismatches, 'coverage': coverage,
                   'first_differences': {name: first for name, (_, first) in comparisons.items() if first},
                   'cpu_routes': cpu, 'host_transfers': transfers, 'wall_s': wall,
                   'passed': bool(coverage['npu_confirmed_graphs']) and not coverage['unknown_graphs']
                             and not any(mismatches.values()) and not cpu and not transfers
                             and sdk.config.get_cpu_fallback() is False}
            print(json.dumps({k: v for k, v in row.items() if k != 'coverage'}), flush=True)
            results.append(row)
    (output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    return int(not all(row['passed'] for row in results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'prepare-exported', 'run'))
    parser.add_argument('output', type=Path)
    parser.add_argument('fixtures', nargs='+', type=Path)
    parser.add_argument('--rows', type=int, default=32, help='0 selects the retained shape')
    parser.add_argument('--pure', action='store_true', help='prepare LayerNorm without the surrounding operations')
    parser.add_argument('--artifact-root', type=Path)
    args = parser.parse_args()
    if args.rows < 0 or args.phase != 'run' and len(args.fixtures) != 1:
        parser.error('prepare needs one fixture and rows must be nonnegative')
    os.environ['FXBX_TRACE_STEPS'] = '1'
    os.environ['FURIOSA_TORCH_PROFILE'] = 'trace'
    torch.set_num_threads(4)
    if args.phase == 'prepare-exported':
        prepare_exported(args.output, args.fixtures[0], args.rows, args.artifact_root)
    elif args.phase == 'prepare':
        prepare(args.output, args.fixtures[0], args.rows, surrounding=not args.pure)
    else:
        raise SystemExit(run(args.output, args.fixtures, args.rows))
