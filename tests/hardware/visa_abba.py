"""Compare one exact linked vISA image with same-shape TCL on an exclusive RNGD.

Run this from a trusted checkout with the Furiosa Torch SDK and fxbX installed.
The four fresh processes retain inputs and results on device across the timed
boundary. Separate vendor profiles establish device execution.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


BOUNDARY = 'resident device inputs, completed launch and device output allocation, no host copies'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def tcl_worker(output, m, n, k, samples):
    import importlib.metadata as metadata
    import torch
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler, RecordFunction
    from fxbex.settings import npu_lock
    from tplmachine.visa_v2 import BENCHMARK_FIXTURE as FIXTURE

    torch.set_num_threads(2)
    sdk.config.set_cpu_fallback(False)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    source = f"""def gemm<M={m}, N={n}, K={k}>(
    a: [M, K]/bf16,
    b: [N, K]/bf16
) -> [M, N]/bf16:
    assert M == {m}
    assert N == {n}
    assert K == {k}
    y: [M, N]/bf16 = tk.EinsumByDpe(
        %0 = read(a)
        %1 = read(b)
        %2 = dpe.exec(%0,%1 -> [M, N])
        write.to([M, N]/bf16)
    )
    return y
"""
    (output/'baseline.tcl').write_text(source)

    def tensor(rows, offset, multiplier, modulo):
        index = torch.arange(rows*k, dtype=torch.int32)
        values = ((index * multiplier + offset) % modulo - modulo//2).float() / FIXTURE['float_scale']
        return values.reshape(rows, k).bfloat16()

    inputs = [(
        tensor(m, offset, FIXTURE['a_multiplier'], FIXTURE['a_modulo']),
        tensor(n, FIXTURE['b_offset'], FIXTURE['b_multiplier'], FIXTURE['b_modulo']),
    ) for offset in FIXTURE['a_offsets']]
    config = sdk.config.CompilerConfig(implicit_type_casting=False, implicit_type_casting_all_activation=False)
    started = time.perf_counter()
    module = sdk.CompileModule.from_module(sdk.TclModule(source), inputs[0], compiler_config=config)
    compile_s = time.perf_counter() - started
    device = torch.device('furiosa:0')
    warm = []
    first = None
    with npu_lock(), torch.inference_mode():
        module = module.to(device)
        stream = sdk.current_stream(device)

        def launch(args):
            result = module(*args)
            result = result if isinstance(result, torch.Tensor) else result[0]
            stream.synchronize()
            return result

        for index, (a, b) in enumerate(inputs):
            resident = (a.to(device), b.to(device))
            stream.synchronize()
            started = time.perf_counter_ns()
            result = launch(resident)
            if index == 0:
                first = (time.perf_counter_ns()-started)/1000
            if result.device.type != 'furiosa' or result.dtype != torch.bfloat16:
                raise RuntimeError('Expected BF16 output on the same NPU')
            actual = result.cpu()
            expected = (a.float() @ b.float().T).bfloat16()
            if not torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16)):
                raise RuntimeError(f'TCL baseline failed the frozen BF16 oracle on fixture {index}')
            if index != 0:
                continue
            for _ in range(8):
                launch(resident)
            for _ in range(samples):
                started = time.perf_counter_ns()
                result = launch(resident)
                warm.append((time.perf_counter_ns()-started)/1000)
                del result
            with Profiler(str(output/'trace.json')):
                time.sleep(.08)
                with RecordFunction('pipeline_inference::visa_abba_tcl'):
                    launch(resident)
                time.sleep(.03)
    trace = json.loads((output/'trace.json').read_text())['traceEvents']
    tasks = [e for e in trace if e.get('ph') == 'X'
             and '::Task' in e.get('name', '') and e.get('dur', 0) > 0]
    fallback = sum('run_by_cpu' in e.get('name', '').lower() or 'cpu_fallback' in e.get('name', '').lower()
                   for e in trace)
    if not tasks or fallback or sdk.config.get_cpu_fallback() is not False:
        raise RuntimeError('TCL baseline requires official NPU Task spans and no CPU fallback')
    task_union_us = 0.0
    last_end = -float('inf')
    for start, end in sorted((e['ts'], e['ts']+e['dur']) for e in tasks):
        task_union_us += max(0.0, end-max(start, last_end))
        last_end = max(end, last_end)
    write_json(output/'measurement.json', {
        'first_us': first, 'warm_us': warm, 'warmups_excluded': 8, 'first_excluded': True,
        'cpu_fallback_count': fallback, 'numerical_pass': True, 'npu_execution_proven': True,
        'fixtures': len(inputs), 'task_events': len(tasks), 'device_task_union_us': task_union_us,
        'compile_s': compile_s,
        'trace_sha256': sha256((output/'trace.json').read_bytes()).hexdigest(),
        'sdk': {p: metadata.version(p) for p in ('torch', 'furiosa-torch', 'furiosa-tcc')},
    })


def checked_member(root, relative, expected_sha):
    from tplmachine.io import file_digest
    member = root/relative
    if not member.resolve().is_relative_to(root) or not member.is_file() or member.is_symlink():
        raise ValueError(f'Invalid linked artifact: {member}')
    if file_digest(member) != expected_sha:
        raise ValueError(f'Linked artifact digest differs: {member}')
    return member


def run(command, output, label, env, fd, timeout):
    with (output/f'{label}.out').open('xb') as stdout, (output/f'{label}.err').open('xb') as stderr:
        subprocess.run(command, cwd=output, env=env, pass_fds=(fd,), stdout=stdout,
                       stderr=stderr, timeout=timeout, check=True)


def visa_worker(runner, output, samples, env, fd, timeout, entry):
    command = [str(runner), 'bench', '--samples', str(samples), '--profile']
    run([*command, '-'], output, 'warm', env, fd, timeout)
    measured = json.loads((output/'warm.out').read_text())
    if (measured.get('backend') != 'furiosa-opt-rt' or measured.get('completed') is not True
            or measured.get('bitwise') is not True or measured.get('fixtures') != 2
            or measured.get('profiled') is not False or measured.get('first_excluded') is not True
            or measured.get('warmups_excluded') != 8 or len(measured.get('warm_us', [])) != samples):
        raise RuntimeError('vISA runner did not complete its frozen unprofiled workload')
    trace_path = output/'profile.jsonl'
    run([*command, str(trace_path)], output, 'profile', dict(env, FURIOSA_OPT_PROFILE='info'), fd, timeout)
    profiled = json.loads((output/'profile.out').read_text())
    if (profiled.get('backend') != 'furiosa-opt-rt' or profiled.get('completed') is not True
            or profiled.get('bitwise') is not True or profiled.get('profiled') is not True):
        raise RuntimeError('vISA profiling process did not complete its numerical checks')
    spans = [row.get('span', {}) for line in trace_path.read_text().splitlines()
             if (row := json.loads(line)).get('target') == 'span::npu']
    completed = [span for span in spans if span.get('ph') == 'Complete' and span.get('kernel') == entry
                 and span.get('name') == 'NPU' and span.get('end_bound') == 'exact'
                 and type(span.get('dur')) is int and span['dur'] > 0]
    if len(completed) != 4 or [span.get('tid') for span in completed] != [0, 1, 0, 1]:
        raise RuntimeError('Expected two completed fixture launches on both vISA clusters')
    return {
        'first_us': measured['first_resident_launch_us'], 'warm_us': measured['warm_us'],
        'warmups_excluded': 8, 'first_excluded': True, 'numerical_pass': True,
        'cpu_fallback_count': 0, 'npu_execution_proven': True,
        'fixtures': measured['fixtures'], 'device_span_events': len(completed),
        'device_cluster_max_cycles': [max(s['dur'] for s in completed[i:i+2]) for i in (0, 2)],
        'trace_sha256': sha256(trace_path.read_bytes()).hexdigest(),
    }


def abba(args):
    from fxbex.settings import npu_lock
    from tplmachine.io import digest, read_json
    from tplmachine.research.npu_lease import external_owners
    from tplmachine.visa_v2 import BENCHMARK_FIXTURE, Gemm, compare_measured

    root = args.build.resolve(strict=True)
    build = read_json(root/'build.json')
    abi = read_json(root/'abi.json')
    gemm = Gemm.parse({'schema': 'furyno5.visa-gemm.v1', 'operation': 'gemm', 'dtype': 'bf16',
                       'rhs_layout': 'nk', **{key: abi[key] for key in ('m', 'n', 'k')}})
    linked = build.get('linked_runner')
    if not linked or linked.get('status') != 'linked_not_executed':
        raise ValueError('Build with --compile --link-runner CANDIDATE before benchmarking')
    workload_sha = digest({'abi': abi, 'fixtures': BENCHMARK_FIXTURE})
    if abi != gemm.abi() or digest(abi) != linked.get('abi_sha256') or workload_sha != linked.get('workload_sha256'):
        raise ValueError('Benchmark ABI and fixtures must match the linked workload')
    project = (root/linked['candidate']).resolve(strict=True)
    if project.parent != root:
        raise ValueError('Linked project must be an immediate child of the build directory')
    runner = checked_member(project, linked['runner'], linked['runner_sha256'])
    image = checked_member(project, 'linked/gemm.image', linked['image_sha256'])
    checked_member(project, 'src/lib.rs', linked['device_source_sha256'])
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output.resolve()
    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               RAYON_NUM_THREADS='8')
    env.pop('FURIOSA_OPT_PROFILE', None)
    with npu_lock() as fd:
        info = json.loads(subprocess.check_output(['furiosa-smi', 'info', '--format', 'json'], timeout=10))
        if len(info) != 1 or info[0].get('arch') != 'rngd':
            raise RuntimeError('Expected exactly one visible RNGD for a matched device comparison')
        device = info[0]
        env['FXBEX_NPU_LOCK_FD'] = str(fd)
        evidence = {
            'schema': 'furyno5.visa-abba.v1', 'candidate': linked['candidate'],
            'source_sha256': linked['device_source_sha256'], 'runner_sha256': linked['runner_sha256'],
            'image_sha256': linked['image_sha256'], 'abi_sha256': linked['abi_sha256'], 'runs': [],
            'environment': {'server': socket.gethostname(), 'device': device['dev_name'],
                            'firmware': device['firmware'], 'device_core_clock': device['core_clock'],
                            'workload_sha256': workload_sha, 'completion_boundary': BOUNDARY,
                            'baseline_runtime': 'Furiosa Torch/TCC', 'candidate_runtime': 'furiosa-opt-rt 0.10.0',
                            'exclusive_npu': True},
        }
        for index, route in enumerate(args.order):
            if owners := external_owners():
                raise RuntimeError(f'NPU is occupied by other processes: {owners}')
            directory = output/f'{index}-{route}'
            directory.mkdir()
            if route == 'A':
                command = [str(args.sdk_python.absolute()), str(Path(__file__).resolve()), '_tcl',
                           str(directory), str(gemm.m), str(gemm.n), str(gemm.k), str(args.samples)]
                run(command, directory, 'tcl', env, fd, args.timeout)
                measurement = json.loads((directory/'measurement.json').read_text())
                runtime = json.dumps(measurement['sdk'], sort_keys=True)
                previous = evidence['environment']['baseline_runtime']
                if previous not in ('Furiosa Torch/TCC', runtime):
                    raise RuntimeError('Installed baseline SDK changed during the comparison')
                evidence['environment']['baseline_runtime'] = runtime
            else:
                measurement = visa_worker(runner, directory, args.samples, env, fd, args.timeout, abi['entry'])
                checked_member(project, runner.relative_to(project), linked['runner_sha256'])
                checked_member(project, image.relative_to(project), linked['image_sha256'])
            measurement.update(route=route, workload_sha256=workload_sha)
            evidence['runs'].append(measurement)
    decision = compare_measured(build, evidence, minimum_gain=args.minimum_gain)
    write_json(output/'evidence.json', evidence)
    write_json(output/'decision.json', decision)
    print(json.dumps(decision, ensure_ascii=False))


def main():
    if len(sys.argv) == 7 and sys.argv[1] == '_tcl':
        tcl_worker(Path(sys.argv[2]), *map(int, sys.argv[3:]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True, help='Root of the trusted linked vISA build')
    parser.add_argument('--output', type=Path, required=True, help='Fresh benchmark report directory')
    parser.add_argument('--sdk-python', type=Path, default=Path(sys.executable))
    parser.add_argument('--samples', type=int, default=101)
    parser.add_argument('--order', choices=('ABBA', 'BAAB'), default='ABBA')
    parser.add_argument('--timeout', type=int, default=180)
    parser.add_argument('--minimum-gain', type=float, default=3)
    args = parser.parse_args()
    if not 20 <= args.samples <= 10000 or args.timeout <= 0:
        parser.error('Expected samples in 20..10000 and a positive subprocess timeout')
    abba(args)


if __name__ == '__main__':
    main()
