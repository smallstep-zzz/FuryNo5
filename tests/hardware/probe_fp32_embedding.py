"""Verify a checkpoint's embedding table on RNGD with checked external token IDs."""
import argparse
import json
import os
from pathlib import Path
import resource
from time import perf_counter

import torch


def main():
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from fxbx import ExecutionFXB
    from fxbex.execution_fxb import ExecutionPlanError
    from safetensors import safe_open
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.execution_plan import export_model
    from tplmachine.public_decompositions import checked_int32_token_ids

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('weight_key')
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--run-only', action='store_true')
    parser.add_argument('--widen-fp16', action='store_true',
                        help='match a runtime that loads checkpoint FP16 weights as FP32')
    args = parser.parse_args()
    os.environ.setdefault('FURIOSA_TORCH_PROFILE', 'trace')
    os.environ['FXBX_TRACE_STEPS'] = '1'
    torch.set_num_threads(3)
    if not args.run_only:
        args.output.mkdir(parents=True, exist_ok=False)
    with safe_open(args.checkpoint, framework='pt', device='cpu') as file:
        weight = file.get_tensor(args.weight_key)
    checkpoint_dtype = str(weight.dtype)
    if args.widen_fp16 and weight.dtype == torch.float16:
        weight = weight.float()
    model = torch.nn.Embedding.from_pretrained(weight)
    ids = torch.load(args.inputs, map_location='cpu', weights_only=True)['input_ids']
    narrowed = checked_int32_token_ids(ids, weight.shape[0])
    package = args.output / 'embedding.fxb'
    if not args.run_only:
        started = perf_counter()
        export_model(model, (narrowed,), package, artifact_root=args.output / 'artifacts')
        metrics = {'compile_s': perf_counter() - started,
                   'compile_child_peak_rss_kib': resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}
        (args.output/'compile.json').write_text(json.dumps(metrics, indent=2)+'\n')
    compile_metrics = args.output/'compile.json'
    metrics = json.loads(compile_metrics.read_text()) if compile_metrics.is_file() else {}
    plan = json.loads((package.with_suffix('.fxb.plan')/'execution-plan.json').read_text())
    calls = []
    tasks = []
    cpu_routes = 0
    with ExecutionFXB(package, weights={'weight': weight}) as runtime, torch.inference_mode():
        assert not get_cpu_fallback()
        invalid = narrowed.clone()
        invalid.view(-1)[0] = weight.shape[0]
        try:
            runtime.predict((invalid,))
        except ExecutionPlanError as error:
            if 'value_range' not in str(error):
                raise
        else:
            raise AssertionError('Invalid ID reached execution')
        changed = (ids + 1) % weight.shape[0] if ids.numel() == 1 else ids.roll(1, -1)
        for source in (ids, changed):
            prepared = checked_int32_token_ids(source, weight.shape[0])
            expected = model(source)
            started = perf_counter()
            actual, = runtime.predict((prepared,))
            assert actual.dtype == expected.dtype and actual.shape == expected.shape
            calls.append({'seconds': perf_counter() - started,
                          'nonidentical': int((actual.view(torch.int32) != expected.view(torch.int32)).sum())})
        for attempt in range(3):
            trace = args.output / f'trace-{attempt}.json'
            with Profiler(str(trace)):
                runtime.predict((narrowed,))
            events = json.loads(trace.read_text())['traceEvents']
            cpu_routes += sum(event.get('name') == 'run_by_cpu' for event in events)
            tasks.extend(event for event in events if '::Task::execution_plan::' in event.get('name', ''))
            coverage = execution_plan_coverage(plan, tasks)
            if not coverage['unknown_graphs'] or cpu_routes:
                break
    report = metrics | {'weight_shape': list(weight.shape), 'dtype': str(weight.dtype), 'checkpoint_dtype': checkpoint_dtype,
              'input_shape': list(ids.shape),
              'input_dtype': str(ids.dtype), 'device_index_dtype': str(narrowed.dtype), 'invalid_id_rejected': True,
              'calls': calls, 'coverage': coverage, 'cpu_routes': cpu_routes}
    (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    if cpu_routes or coverage['unknown_graphs'] or any(call['nonidentical'] for call in calls):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
