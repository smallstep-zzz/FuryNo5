"""Compare FLUX.2 V-head packing using real projection outputs and matched ABI."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns, sleep

import torch

from bench_rotate import pack_stats
from value_layout import LAYOUT_KERNEL


def main():
    import furiosa.torch as ft
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import lock_path
    from safetensors.torch import load_file

    cli = ArgumentParser(description=__doc__)
    for name in ('plan', 'replacement', 'fixture', 'output'):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plan = json.loads(args.plan.read_text())
    old = plan['kernels'][LAYOUT_KERNEL]
    new = json.loads(args.replacement.read_text())
    assert (plan['compatibility'], plan['compiler_identity']) == (new['compatibility'], new['compiler_identity'])
    assert all(old['abi'][key] == new['abi'][key] for key in ('inputs', 'outputs'))
    ft.config.set_cpu_fallback(False)
    ft.set_fusion(8)
    ft.set_mesh_kind(ft.MeshKind.Single())
    dev = torch.device('furiosa:0')
    cases = load_file(args.fixture)
    report = {'compatibility': plan['compatibility'], 'compiler_identity': plan['compiler_identity'],
              'validation': {}, 'trace': {}, 'candidate_compile_s': new['compile_seconds'],
              'baseline_sha256': old['edf_sha256'], 'candidate_sha256': new['edf_sha256']}
    path = lock_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lease, torch.inference_mode():
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runners = {}
        for name, rec in (('baseline', old), ('gather', new)):
            raw = Path(rec['edf_path']).read_bytes()
            assert sha256(raw).hexdigest() == rec['edf_sha256']
            runners[name] = ft.Runnable(ft.ir.Runnable.from_serialized_edf(raw)).to(dev)
        sync = ft.current_stream(dev).synchronize
        resident = {name: x.to(dev) for name, x in cases.items()}

        def predict(variant, key):
            result = runners[variant](resident[key])
            return result[0] if isinstance(result, (list, tuple)) else result

        for key, x in cases.items():
            ref = x[..., 6144:].reshape(1,1152,24,128).permute(0,2,1,3).contiguous()
            checks = {mode: torch.equal(predict(mode, key).cpu().view(torch.int16), ref.view(torch.int16))
                      for mode in runners}
            assert all(checks.values()), (key, checks)
            report['validation'][key] = checks
        cases = list(cases)
        for label, cpu_finish in (('resident_completed', False), ('to_cpu', True)):
            values = {mode: [] for mode in runners}
            for iteration in range(30):
                for mode in (list(runners) if iteration % 2 == 0 else list(reversed(runners))):
                    start = perf_counter_ns()
                    y = predict(mode, cases[iteration % len(cases)])
                    if cpu_finish:
                        y.cpu()
                    else:
                        sync()
                    values[mode].append((perf_counter_ns() - start) / 1e6)
            report[label] = {mode: pack_stats(times) for mode, times in values.items()}
        for mode in runners:
            for i in range(3):
                trace = args.output / f'{mode}.{i}.trace.json'
                with Profiler(str(trace)):
                    for _ in range(2):
                        sleep(.012)
                        predict(mode, cases[0]).cpu()
                events = json.loads(trace.read_text())['traceEvents']
                tasks = sum('::Task' in e.get('name', '') for e in events)
                cpu = sum('run_by_cpu' in e.get('name', '') for e in events)
                if tasks and not cpu:
                    report['trace'][mode] = {'npu_tasks': tasks, 'cpu_fallback': cpu,
                                             'sha256': sha256(trace.read_bytes()).hexdigest()}
                    break
    (args.output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    assert set(report['trace']) == {'baseline', 'gather'}
    print({k: {n: v['p50_ms'] for n,v in report[k].items()} for k in ('resident_completed','to_cpu')}, flush=True)


if __name__ == '__main__':
    main()
