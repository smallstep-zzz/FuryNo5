"""Compare the retained FLUX.2 rotation EDF to the signed pair permutation."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns, sleep

import torch

ROTATION_KERNEL = '4768841ef7a655ac4515403a'


def matrix(width):
    weight = torch.zeros(width, width, dtype=torch.bfloat16)
    i = torch.arange(0, width, 2)
    weight[i, i + 1] = -1
    weight[i + 1, i] = 1
    return weight


def swap_pairs(x):
    paired = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack((-paired[..., 1], paired[..., 0]), -1).flatten(-2)


def pack_stats(samples):
    return {'p50_ms': median(samples), 'p95_ms': quantiles(samples, n=20, method='inclusive')[-1],
            'samples_ms': samples}


def main():
    import fcntl
    import furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import lock_path
    from safetensors.torch import load_file

    cli = ArgumentParser(description=__doc__)
    cli.add_argument('plan', type=Path)
    cli.add_argument('candidate', type=Path)
    cli.add_argument('activations', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()

    plan = json.loads(args.plan.read_text())
    baseline = plan['kernels'][ROTATION_KERNEL]
    candidate = json.loads(args.candidate.read_text())
    assert plan['compatibility'] == candidate['compatibility']
    assert plan['compiler_identity'] == candidate['compiler_identity']
    assert baseline['abi']['outputs'] == candidate['abi']['outputs']
    assert baseline['abi']['inputs'][:1] == candidate['abi']['inputs']
    raw = {}
    for name, record in [('dense', baseline), ('pair_swap', candidate)]:
        code = Path(record['edf_path']).read_bytes()
        assert sha256(code).hexdigest() == record['edf_sha256']
        raw[name] = code
    evidence = {'device': 'furiosa:0', 'compatibility': plan['compatibility'],
                'compiler_identity': plan['compiler_identity'], 'validation': {}, 'trace': {},
                'dense_edf_sha256': baseline['edf_sha256'], 'pair_swap_edf_sha256': candidate['edf_sha256']}
    args.output.mkdir(parents=True, exist_ok=False)
    cases = load_file(args.activations)
    width = cases[next(iter(cases))].shape[-1]
    weight = matrix(width)
    ft.config.set_cpu_fallback(False)
    ft.set_fusion(8)
    ft.set_mesh_kind(ft.MeshKind.Single())
    dev = torch.device('furiosa:0')
    lease_path = lock_path()
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    with lease_path.open('a') as lease, torch.inference_mode():
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runners = {name: ft.Runnable(ft.ir.Runnable.from_serialized_edf(code)).to(dev)
                   for name, code in raw.items()}
        packed_weight = weight.to(dev)
        samples = {k: x.to(dev) for k, x in cases.items()}
        def run(name, case):
            inputs = (samples[case], packed_weight) if name == 'dense' else (samples[case],)
            result = runners[name](*inputs)
            return result[0] if isinstance(result, (tuple, list)) else result

        for name, value in cases.items():
            assert torch.isfinite(value).all()
            cpu = swap_pairs(value)
            torch.testing.assert_close(cpu, torch.nn.functional.linear(value, weight), atol=0, rtol=0)
            actual = {mode: run(mode, name).cpu() for mode in runners}
            for result in actual.values():
                torch.testing.assert_close(result, cpu, atol=0, rtol=0)
            a, b = actual['dense'], actual['pair_swap']
            evidence['validation'][name] = {'elements': a.numel(), 'max_abs': float((a - b).abs().max()),
                'bit_differences': int((a.view(torch.int16) != b.view(torch.int16)).sum()),
                'zero_only_bit_differences': bool((a[a.view(torch.int16) != b.view(torch.int16)] == 0).all())}

        sync = ft.current_stream(dev).synchronize
        sample = next(iter(cases))
        for mode in runners:
            for _ in range(3):
                run(mode, sample).cpu()
        timings = {mode: [] for mode in runners}
        compute = {mode: [] for mode in runners}
        for cpu_finish, results in ((False, compute), (True, timings)):
            for batch in range(8):
                order = list(runners) if batch % 2 == 0 else list(reversed(runners))
                for mode in order:
                    for i in range(5):
                        name = list(cases)[(batch + i) % len(cases)]
                        start = perf_counter_ns()
                        result = run(mode, name)
                        if cpu_finish:
                            result.cpu()
                        else:
                            sync()
                        results[mode].append((perf_counter_ns() - start) / 1e6)
        evidence['resident_input_to_cpu_output'] = {k: pack_stats(v) for k, v in timings.items()}
        if all(compute.values()):
            evidence['resident_device_sync'] = {k: pack_stats(v) for k, v in compute.items()}
        for mode in runners:
            attempts = []
            for attempt in range(3):
                trace = args.output / f'{mode}.{attempt}.trace.json'
                with Profiler(str(trace)):
                    for _ in range(3):
                        sleep(.015)
                        run(mode, sample).cpu()
                events = json.loads(trace.read_text())['traceEvents']
                tasks = [e for e in events if '::Task' in e.get('name', '')]
                cpu = sum('run_by_cpu' in e.get('name', '') for e in events)
                attempts.append({'npu_tasks': len(tasks), 'run_by_cpu': cpu,
                    'trace_sha256': sha256(trace.read_bytes()).hexdigest()})
                if tasks or cpu:
                    break
            evidence['trace'][mode] = attempts
    (args.output / 'result.json').write_text(json.dumps(evidence, indent=2) + '\n')
    print(json.dumps({k: {n: v['p50_ms'] for n, v in tx.items()} for k, tx in evidence.items() if k.startswith('resident')}))
    assert all(rows[-1]['npu_tasks'] and not rows[-1]['run_by_cpu'] for rows in evidence['trace'].values())


if __name__ == '__main__':
    main()
