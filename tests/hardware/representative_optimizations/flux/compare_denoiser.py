"""Compare real FLUX.2 512x512 denoiser checkpoints before and after rotation replacement."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter, perf_counter_ns

from bench_rotate import pack_stats


def main():
    import torch
    import furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import delegate_npu_lock, lock_path
    from fxbx import ExecutionFXB
    from safetensors.torch import load_file
    from tplmachine.evidence import execution_plan_coverage

    cli = ArgumentParser(description=__doc__)
    cli.add_argument('baseline', type=Path)
    cli.add_argument('candidate', type=Path)
    cli.add_argument('reference', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--repeats', type=int, default=2)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    reference = load_file(args.reference)
    samples = [(reference[f'hidden_states{i}'], reference['encoder_hidden_states'],
                reference[f'timestep{i}']) for i in range(4)]
    expected = [reference[f'out{i}'] for i in range(4)]
    packages = {'baseline': args.baseline, 'candidate': args.candidate}
    report = {'reference_cases': len(samples), 'package_sha256': {
        k: sha256(v.read_bytes()).hexdigest() for k, v in packages.items()},
        'trace': {}, 'timing': {}, 'cpu_fallback_enabled': False}
    outputs, timings = {}, {name: [] for name in packages}
    ft.config.set_cpu_fallback(False)
    lease_path = lock_path()
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    with lease_path.open('a') as lease, torch.inference_mode():
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with delegate_npu_lock(lease.fileno()):
            for variant in ('baseline', 'candidate', 'candidate', 'baseline'):
                os.environ.pop('FXBX_TRACE_STEPS', None)
                start = perf_counter()
                with ExecutionFXB(packages[variant]) as runner:
                    timing = report['timing'].setdefault(variant, {'load_s': []})
                    timing['load_s'].append(perf_counter() - start)
                    print(variant, 'loaded', timing['load_s'][-1], flush=True)
                    timing['steps'] = len(runner.plan['entries']['forward']['steps'])
                    runner.predict(samples[0])
                    first_output = None
                    if variant not in outputs:
                        first_output = []
                    for _ in range(args.repeats):
                        for i, sample in enumerate(samples):
                            start = perf_counter_ns()
                            y = runner.predict(sample)[0]
                            timings[variant].append((perf_counter_ns() - start) / 1e6)
                            if first_output is not None and len(first_output) < len(samples):
                                first_output.append(y)
                    if first_output is not None:
                        outputs[variant] = first_output
                        rel = [float((a.float() - b.float()).norm() / b.float().norm())
                               for a, b in zip(first_output, expected, strict=True)]
                        timing['relative_l2_vs_cpu_pipeline'] = rel
                        trace_path = args.output / f'{variant}.trace.json'
                        os.environ['FXBX_TRACE_STEPS'] = '1'
                        try:
                            with Profiler(str(trace_path)):
                                traced = runner.predict(samples[0])[0]
                        finally:
                            os.environ.pop('FXBX_TRACE_STEPS', None)
                        torch.testing.assert_close(traced, first_output[0], atol=0, rtol=0)
                        events = json.loads(trace_path.read_text())['traceEvents']
                        cover = execution_plan_coverage(runner.plan, events)
                        report['trace'][variant] = {k: v for k, v in cover.items()
                                                    if k != 'static_preparation_steps'}
                        report['trace'][variant].update(
                            task_events=sum('::Task' in e.get('name', '') for e in events),
                            run_by_cpu=sum('run_by_cpu' in e.get('name', '') for e in events),
                            sha256=sha256(trace_path.read_bytes()).hexdigest(),
                        )
                        assert not report['trace'][variant]['run_by_cpu']
                        del events
                print(variant, 'measured', pack_stats(timings[variant])['p50_ms'], flush=True)
    report['bitwise_equal'] = [torch.equal(a.view(torch.int16), b.view(torch.int16))
                                for a, b in zip(outputs['baseline'], outputs['candidate'], strict=True)]
    report['max_abs_variant_difference'] = [float((a - b).abs().max())
                                            for a,b in zip(outputs['baseline'], outputs['candidate'], strict=True)]
    for name, samples in timings.items():
        report['timing'][name].update(pack_stats(samples))
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
