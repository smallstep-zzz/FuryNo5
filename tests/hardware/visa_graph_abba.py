"""Qualify a static two-projection graph against the official SDK and literal TCL."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time


SHAPES = (256, 64, 256)


def fixture_inputs(seed):
    import torch

    m, k, _ = SHAPES
    values = ((torch.arange(m*k, dtype=torch.int32) * 11 + 7 * seed) % 29 - 14).float() / 32
    return (values.reshape(m, k).bfloat16(),)


def create_fixture(path):
    import torch

    _, k, hidden = SHAPES

    class TwoProjection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = torch.nn.Linear(k, hidden, bias=False, dtype=torch.bfloat16)
            self.down = torch.nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)

        def forward(self, x):
            return self.down(torch.relu(self.up(x)))

    model = TwoProjection().eval()
    rows = torch.arange(hidden)
    with torch.no_grad():
        for index, layer in enumerate((model.up, model.down)):
            layer.weight.zero_()
            width = layer.weight.shape[1]
            for offset, scale in enumerate((0.25, -0.125, 0.0625, -0.03125)):
                columns = (rows * (5 + 2 * index) + 11 * offset + 3 * index) % width
                layer.weight[rows, columns] = scale
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(torch.export.export(model, fixture_inputs(0)), path)


def originals(exported):
    import torch

    with torch.inference_mode():
        model = torch.export.load(exported).module()
        return [model(*fixture_inputs(seed)) for seed in (0, 1)]


def require_equal(actual, expected):
    import torch

    if (actual.shape != expected.shape or actual.dtype != expected.dtype
            or not torch.equal(actual.cpu(), expected)):
        raise RuntimeError('Graph output differs from the independent PyTorch BF16 reference')


def sdk_worker(route, exported, output, samples):
    import importlib.metadata as metadata

    import torch
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler, RecordFunction
    from fxbex.settings import npu_lock
    from tplmachine.io import file_digest, write_json
    from tplmachine.visa_graph import plan_export, tcl_baseline

    torch.set_num_threads(2)
    sdk.config.set_cpu_fallback(False)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    config = sdk.config.CompilerConfig(implicit_type_casting=False, implicit_type_casting_all_activation=False)
    expected = originals(exported)
    if route == 'tcl':
        plan, constants = plan_export(exported)
        source = tcl_baseline(plan)
        path = output/'baseline.tc'
        path.write_text(source.dsl)
        source_sha256 = file_digest(path)
        argument_sets = []
        for seed in (0, 1):
            bindings = dict(zip(plan['inputs'], fixture_inputs(seed), strict=True), **constants)
            argument_sets.append(tuple(bindings[name] for name in source.input_ids))
    else:
        source_sha256 = None
        argument_sets = [fixture_inputs(seed) for seed in (0, 1)]

    started = time.perf_counter()
    if route == 'tcl':
        module = sdk.CompileModule.from_module(sdk.TclModule(source.dsl), argument_sets[0], compiler_config=config)
    else:
        module = sdk.CompileModule.from_exported(torch.export.load(exported), compiler_config=config)
    compile_s = time.perf_counter()-started
    device = torch.device('furiosa:0')
    with npu_lock(), torch.inference_mode():
        module = module.to(device)
        stream = sdk.current_stream(device)

        def launch(arguments):
            value = module(*arguments)
            stream.synchronize()
            return value if isinstance(value, torch.Tensor) else value[0]

        resident = [tuple(value.to(device) for value in arguments) for arguments in argument_sets]
        stream.synchronize()
        started = time.perf_counter_ns()
        result = launch(resident[0])
        first_us = (time.perf_counter_ns()-started)/1000
        if result.device.type != 'furiosa':
            raise RuntimeError('Expected a resident RNGD output')
        del result
        for _ in range(8):
            launch(resident[0])
        warm_us = []
        for _ in range(samples):
            started = time.perf_counter_ns()
            result = launch(resident[0])
            warm_us.append((time.perf_counter_ns()-started)/1000)
            del result
        for arguments, reference in zip(resident, expected, strict=True):
            require_equal(launch(arguments), reference)
        trace_path = output/'official.json'
        with Profiler(str(trace_path)):
            time.sleep(.08)
            with RecordFunction('pipeline_inference::visa_graph_abba'):
                launch(resident[0])
            time.sleep(.03)

    trace = json.loads(trace_path.read_text())['traceEvents']
    tasks = [row for row in trace if row.get('ph') == 'X' and '::Task' in row.get('name', '')
             and row.get('dur', 0) > 0]
    fallback = [row for row in trace if ('run_by_cpu' in row.get('name', '').lower()
                                        or 'cpu_fallback' in row.get('name', '').lower())]
    if not tasks or fallback or sdk.config.get_cpu_fallback() is not False:
        raise RuntimeError('Official profiler requires real NPU tasks with no model CPU fallback')
    write_json(output/'measurement.json', {
        'first_us': first_us, 'warm_us': warm_us, 'warmups_excluded': 8, 'first_excluded': True,
        'numerical_fixtures': len(expected), 'cpu_fallback_count': len(fallback), 'compile_s': compile_s,
        'tcl_source_sha256': source_sha256, 'trace_sha256': file_digest(trace_path),
        'tcl_semantic_sha256': source.semantic_digest if route == 'tcl' else None,
        'task_events': len(tasks),
        'versions': {name: metadata.version(name) for name in ('torch', 'furiosa-torch', 'furiosa-tcc')},
    })


def visa_worker(executable, registry, plan, output, inputs, expected, samples, env, lock_fd, timeout):
    import torch
    from tplmachine.io import file_digest, write_json
    from visa_abba import run

    run([str(executable), 'bench', '--input-dir', str(inputs[0]), '--samples', str(samples)],
        output, 'warm', env, lock_fd, timeout)
    timings = json.loads((output/'warm.out').read_text())
    if (timings.get('backend') != 'furiosa-opt-rt' or timings.get('completed') is not True
            or timings.get('kernels') != len(registry) or timings.get('warmups_excluded') != 8
            or len(timings.get('warm_us', [])) != samples):
        raise RuntimeError('Native runner did not complete the sealed benchmark')
    expected_entries = {row['entry'] for row in registry}
    traces = []
    for seed, (fixture, reference) in enumerate(zip(inputs, expected, strict=True)):
        result_dir = output/f'output-{seed}'
        trace = output/f'official-{seed}.jsonl'
        command = [str(executable), 'run', '--input-dir', str(fixture), '--output-dir', str(result_dir),
                   '--profile', str(trace)]
        run(command, output, f'npu-{seed}', dict(env, FURIOSA_OPT_PROFILE='info'), lock_fd, timeout)
        result = json.loads((output/f'npu-{seed}.out').read_text())
        if (result.get('backend') != 'furiosa-opt-rt' or result.get('completed') is not True
                or result.get('intermediate_host_transfers') != 0 or result.get('kernels') != len(registry)):
            raise RuntimeError('Native graph did not complete all resident steps')
        value = torch.frombuffer(bytearray((result_dir/f"{plan['outputs'][0]}.bf16").read_bytes()),
                                 dtype=torch.bfloat16).reshape(reference.shape)
        require_equal(value, reference)
        spans = [row.get('span', {}) for line in trace.read_text().splitlines()
                 if (row := json.loads(line)).get('target') == 'span::npu']
        completed = [span for span in spans if span.get('ph') == 'Complete' and span.get('name') == 'NPU'
                     and span.get('end_bound') == 'exact' and type(span.get('dur')) is int and span['dur'] > 0]
        if {span['kernel'] for span in completed} != expected_entries:
            raise RuntimeError('Official profile does not account for every linked vISA entry')
        traces.append({'seed': seed, 'sha256': file_digest(trace),
                       'max_cluster_cycles': {name: max(span['dur'] for span in completed if span['kernel'] == name)
                                              for name in sorted(expected_entries)}})
    measurement = {'first_us': timings['first_resident_launch_us'], 'warm_us': timings['warm_us'],
                   'warmups_excluded': 8, 'first_excluded': True, 'numerical_fixtures': len(expected),
                   'cpu_fallback_count': 0, 'traces': traces}
    write_json(output/'measurement.json', measurement)
    return measurement


def benchmark(args):
    from hashlib import sha256
    import math
    import socket
    import torch
    from fxbex.settings import npu_lock
    from tplmachine.io import file_digest, read_json, write_json
    from tplmachine.research.npu_lease import external_owners
    from tplmachine.visa_graph import plan_export
    from tplmachine.visa_graph_selection import GRAPH_ABBA_SCHEMA, RESIDENT_SCOPE
    from visa_abba import checked_member, run

    root = args.build.resolve(strict=True)
    exported = args.exported.resolve(strict=True)
    build = read_json(root/'build.json')
    plan, constants = plan_export(exported)
    if (build.get('status') != 'linked_not_executed' or build.get('export_sha256') != file_digest(exported)
            or plan != read_json(root/'plan.json')):
        raise ValueError('Expected the linked build for the exact benchmark capture')
    if len(plan['inputs']) != 1 or len(plan['outputs']) != 1 or plan['values'][plan['inputs'][0]]['shape'] != list(SHAPES[:2]):
        raise ValueError('Expected the fixed two-projection benchmark ABI')
    files = build['compiled_files']
    for path, sha in {**build['sources'], **files}.items():
        checked_member(root, path, sha)
    runner_path = 'project/'+build['generated']['runner']
    runner = checked_member(root, runner_path, files[runner_path])
    registry = read_json(root/'compiled/registry/registry.json')['entries']
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    expected = originals(exported)
    inputs = []
    for seed in (0, 1):
        directory = output/f'input-{seed}'
        directory.mkdir()
        bindings = dict(zip(plan['inputs'], fixture_inputs(seed), strict=True), **constants)
        for name, tensor in bindings.items():
            data = tensor.contiguous().view(torch.uint8).numpy().tobytes()
            if name in constants and build['sources'].get(f'weights/{name}.bf16') != sha256(data).hexdigest():
                raise ValueError(f'Benchmarked constant differs from the packaged weight: {name}')
            (directory/f'{name}.bf16').write_bytes(data)
        inputs.append(directory)

    env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', RAYON_NUM_THREADS='4')
    env.pop('FURIOSA_OPT_PROFILE', None)
    runs = {route: [] for route in ('sdk', 'tcl', 'visa')}
    source_files = {}
    failures = []
    # Both baselines bracket the same unprofiled vISA pair, giving two crossed comparisons.
    order = ('sdk', 'tcl', 'visa', 'visa', 'tcl', 'sdk')
    with npu_lock() as lock_fd:
        card, = json.loads(subprocess.check_output(['furiosa-smi', 'info', '--format', 'json'], timeout=10))
        if card.get('arch') != 'rngd':
            raise RuntimeError('Expected exactly one visible RNGD')
        env['FXBEX_NPU_LOCK_FD'] = str(lock_fd)
        for index, route in enumerate(order):
            if owners := external_owners():
                raise RuntimeError(f'NPU is occupied by other processes: {owners}')
            directory = output/f'{index}-{route}'
            directory.mkdir()
            try:
                if route == 'visa':
                    result = visa_worker(runner, registry, plan, directory, inputs, expected,
                                         args.samples, env, lock_fd, args.timeout)
                else:
                    command = [str(args.sdk_python.absolute()), str(Path(__file__).resolve()), '_sdk', route,
                               str(exported), str(directory), str(args.samples)]
                    run(command, directory, 'sdk', env, lock_fd, args.timeout)
                    result = read_json(directory/'measurement.json')
                paths = [directory/'measurement.json']
                if route == 'visa':
                    paths.append(directory/'warm.out')
                    paths.extend(directory/f"official-{trace['seed']}.jsonl" for trace in result['traces'])
                else:
                    paths.append(directory/'official.json')
                    if route == 'tcl':
                        paths.append(directory/'baseline.tc')
                source_files.update({str(path.relative_to(output)): file_digest(path) for path in paths})
                runs[route].append(result)
            except (subprocess.SubprocessError, RuntimeError) as error:
                failures.append({'route': route, 'attempt': index, 'error': str(error)})

    summaries = {}
    for route, results in runs.items():
        if len(results) == 2:
            warm = sorted(value for result in results for value in result['warm_us'])
            summaries[route] = {'median_us': median(warm), 'p95_us': warm[math.ceil(.95*len(warm))-1],
                                'first_us': [result['first_us'] for result in results], 'samples': len(warm)}
    report = {'schema': GRAPH_ABBA_SCHEMA, 'status': 'passed' if not failures else 'partial',
              'scope': RESIDENT_SCOPE,
              'run_order': order, 'exclusive_npu': True, 'server': socket.gethostname(), 'device': card,
              'runner_sha256': file_digest(runner), 'export_sha256': file_digest(exported),
              'runs': runs, 'source_files': source_files, 'summary': summaries, 'failures': failures}
    write_json(output/'comparison.json', report)
    print(json.dumps({'status': report['status'], 'summary': summaries, 'failures': failures}))
    return int(bool(failures))


def main():
    if len(sys.argv) == 6 and sys.argv[1] == '_sdk':
        sdk_worker(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='action', required=True)
    fixture = subcommands.add_parser('fixture')
    fixture.add_argument('output', type=Path)
    run = subcommands.add_parser('compare')
    run.add_argument('--build', type=Path, required=True)
    run.add_argument('--exported', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--sdk-python', type=Path, default=Path(sys.executable))
    run.add_argument('--samples', type=int, default=101)
    run.add_argument('--timeout', type=int, default=240)
    args = parser.parse_args()
    if args.action == 'fixture':
        create_fixture(args.output)
        return 0
    if not 20 <= args.samples <= 10000 or args.timeout <= 0:
        parser.error('Expected samples in 20..10000 and a positive subprocess timeout')
    return benchmark(args)


if __name__ == '__main__':
    raise SystemExit(main())
