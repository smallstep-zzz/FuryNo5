"""Compare two compiled execution plans with the same input, reference and SDK."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import time

from bench_aten_regions import make_reproducer


def measure_pair(packages, cases, reference, root, *, calls=15, rtol=.02, atol=.02,
                 validate_reference=None):
    import fcntl
    import torch
    import furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import delegate_npu_lock, lock_path
    from fxbx import ExecutionFXB
    from tplmachine.evidence import execution_plan_coverage

    ft.config.set_cpu_fallback(False)
    path = lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    measurements = {key: {'warm_median_ms': []} for key in packages}
    results = {}
    os.environ.pop('FXBX_TRACE_STEPS', None)
    with path.open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with delegate_npu_lock(lease.fileno()), torch.no_grad():
            for variant in ('off', 'partial', 'partial', 'off'):
                result = measurements[variant]
                started = time.perf_counter()
                with ExecutionFXB(packages[variant]) as runner:
                    result.setdefault('load_s', []).append(time.perf_counter() - started)
                    result['steps'] = len(runner.plan['entries']['forward']['steps'])
                    for _ in range(3):
                        runner.predict(cases[0])
                    samples = []
                    for _ in range(calls):
                        started = time.perf_counter_ns()
                        runner.predict(cases[0])  # CPU output observes completion.
                        samples.append((time.perf_counter_ns() - started) / 1e6)
                    result['warm_median_ms'].append(median(samples))
                    if variant in results:
                        continue
                    results[variant] = [runner.predict(case) for case in cases]
                    result['relative_l2'] = []
                    for expected, actual in zip(reference, results[variant], strict=True):
                        for x, y in zip(expected, actual, strict=True):
                            if validate_reference is None:
                                torch.testing.assert_close(y, x, rtol=rtol, atol=atol)
                            else:
                                validate_reference(x, y)
                            result['relative_l2'].append(float(
                                (x.float() - y.float()).norm() / x.float().norm().clamp_min(1e-12)))
                    trace = root / (variant + '-trace.json')
                    os.environ['FXBX_TRACE_STEPS'] = '1'
                    try:
                        with Profiler(str(trace)):
                            traced = runner.predict(cases[0])
                    finally:
                        os.environ.pop('FXBX_TRACE_STEPS', None)
                    for x, y in zip(results[variant][0], traced, strict=True):
                        torch.testing.assert_close(y, x, rtol=rtol, atol=atol)
                    events = json.loads(trace.read_text())['traceEvents']
                    coverage = execution_plan_coverage(runner.plan, events)
                    cpu = sum('run_by_cpu' in e.get('name', '') for e in events)
                    result.update(npu_steps=coverage['npu_confirmed_graphs'],
                                  unknown_steps=coverage['unknown_graphs'], cpu_fallback_events=cpu,
                                  npu_tasks=sum('::Task::' in e.get('name', '') for e in events))
                    if coverage['unknown_graphs'] or cpu or not coverage['npu_confirmed_graphs']:
                        raise AssertionError(result)
    equal = True
    for baseline, candidate in zip(results['off'], results['partial'], strict=True):
        for x, y in zip(baseline, candidate, strict=True):
            torch.testing.assert_close(y, x, rtol=rtol, atol=atol)
            equal &= torch.equal(x, y)
    for data in measurements.values():
        data['median_ms'] = median(data['warm_median_ms'])
    return {'measurements': measurements, 'bitwise_equal': equal, 'rtol': rtol, 'atol': atol,
            'speedup': measurements['off']['median_ms'] / measurements['partial']['median_ms'],
            'timing_scope': 'unprofiled SDK execution, including host transfer and completed CPU result'}


def benchmark_region(region, root, *, artifact_root):
    import torch
    from tplmachine.execution_plan import export_model
    model, inputs = make_reproducer(region)
    cases = [inputs, tuple(x.mul(-.5) for x in inputs)]
    with torch.no_grad():
        reference = [model(*case) for case in cases]
    build = {}
    packages = {}
    for policy in ('off', 'partial'):
        packages[policy] = root / (policy + '.fxbx')
        build[policy] = export_model(model, inputs, packages[policy], artifact_root=artifact_root,
                                     compile_workers=2, region_fusion=policy, region_compile_limit=2)
    summary = {'region': region, 'build': {k: {'steps': v['execution_steps'],
               'timings_s': v['timings_s'], 'fusion': v['fusion']} for k,v in build.items()}}
    if build['partial']['execution_steps'] >= build['off']['execution_steps']:
        summary['status'] = 'no_fusion'
    else:
        summary.update(measure_pair(packages, cases, reference, root), status='measured')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('regions', type=Path, help='JSON mapping case names to region specs')
    parser.add_argument('output', type=Path)
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--case', help='Run one named case in this process')
    args = parser.parse_args()
    regions = json.loads(args.regions.read_text())
    if args.case is not None:
        if args.case not in regions:
            parser.error('unknown case: ' + args.case)
        regions = {args.case: regions[args.case]}
    args.output.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(2)
    for name, region in regions.items():
        if not name or name in ('.', '..') or Path(name).name != name:
            parser.error('case names must be single path components')
        root = args.output / name
        root.mkdir()
        try:
            report = benchmark_region(region, root, artifact_root=args.artifact_root)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            report = {'status': 'failed', 'error': str(exc)}
        (root / 'result.json').write_text(json.dumps(report, indent=2))
        print(json.dumps({'case':name, **{k:v for k,v in report.items() if k != 'region'}}), flush=True)


if __name__ == '__main__':
    main()
