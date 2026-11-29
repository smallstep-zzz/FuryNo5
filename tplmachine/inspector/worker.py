"""Isolated SDK worker. The parent retains the device lease until this exits."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback


def union_us(events):
    intervals = sorted((e['ts'], e['ts'] + e['dur']) for e in events
                       if e.get('ph') == 'X' and isinstance(e.get('ts'), (int, float))
                       and isinstance(e.get('dur'), (int, float)) and e['dur'] >= 0)
    end, total = -math.inf, 0
    for start, stop in intervals:
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def check_runtime_requirements(compatibility, version=None):
    from importlib import metadata
    version = version or metadata.version
    expected = (compatibility or {}).get('packages') or {}
    actual = {}
    for name, required in expected.items():
        try:
            actual[name] = version(name)
        except metadata.PackageNotFoundError:
            actual[name] = None
        if actual[name] != required:
            raise ValueError(f'Runtime dependency mismatch before model load: {name} requires {required}, installed {actual[name]}')
    return {'status': 'matched' if expected else 'not_declared', 'actual': actual}


def predict_trace_plan(component, entry):
    steps = component['entries'][entry]['steps']
    if component['kind'] == 'execution-plan':
        return {'steps': [{'kernel': s['kernel']} for s in steps],
                'kernels': {s['kernel']: {'execution_kind': component['kernels'][s['kernel']].get('execution_kind', 'npu_compute')}
                            for s in steps}}
    if not steps or any(s.get('mapping_kind') != 'recorded_macro_dispatch' for s in steps):
        return {'steps': [], 'kernels': {}}
    return {'steps': [{k: s[k] for k in ('kernel', 'mapping_kind', 'trace_marker')} for s in steps],
            'kernels': {s['kernel']: {'execution_kind': 'npu_compute'} for s in steps}}


def trace_summary(events, steps=(), entry='forward'):
    from .profiling import device_profile
    tasks = [e for e in events if '::Task' in e.get('name', '')]
    cpu = [e for e in events if 'run_by_cpu' in e.get('name', '').lower()
           or 'cpu_fallback' in e.get('name', '').lower()]
    # Large plans can have90k steps; index native markers instead of rescanning the trace per step.
    task_markers, host_names = {}, {}
    for event in events:
        name = event.get('name', '')
        host_names.setdefault(name, []).append(event)
        if '::Task::' in name:
            task_markers.setdefault(name.rsplit('::Task::', 1)[1], []).append(event)
    rows = []
    for i, step in enumerate(steps):
        marker = f"execution_plan::{entry}::{i}::{step['kernel']}"
        alias=step.get('trace_marker') if step.get('mapping_kind')=='recorded_macro_dispatch' else None
        if alias:
            matched = [e for e in tasks if ('::Task::' in e.get('name','') and
                       e['name'].split('::Task::',1)[1].startswith(alias)) or e.get('name', '').endswith('::Task::' + marker)]
            host = [e for e in events if e.get('name','').startswith(alias) or e.get('name') == marker]
        else:
            matched = task_markers.get(marker, [])
            host = host_names.get(marker, [])
        rows.append({'step': str(i), 'kernel': step['kernel'], 'npu_task_events': len(matched),
                     'device_union_us': union_us(matched) if matched else None,
                     'profiled_host_us': union_us(host) if host else None})
    return {'tool': 'furiosa.torch.profiler.Profiler', 'npu_task_events': len(tasks),
            'cpu_route_events': len(cpu), 'device_union_us': union_us(tasks),
            'steps': rows, 'device_profile': device_profile(events),
            'scope': 'separate profiled request; overlapping device intervals merged; native step tracing may differ from prepared replay/merge'}


def save(path, value, *, compact=False):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                              indent=None if compact else 2, separators=(',', ':') if compact else None))
    tmp.replace(path)


def omit_empty_step_metrics(attribution):
    """Keep missing correlations as a count instead of thousands of empty rows."""
    rows = attribution['steps']
    kept = [row for row in rows if row.get('npu_task_events')
            or any(row.get(key) is not None for key in ('device_union_us', 'profiled_host_us'))]
    attribution['unattributed_steps'] = len(rows)-len(kept)
    attribution['steps'] = kept


def run(config, directory):
    dependencies = check_runtime_requirements(config.get('compatibility'))
    import torch
    import furiosa.torch as sdk
    from furiosa.torch import config as sdk_config
    from furiosa.torch.profiler import Profiler
    sdk_config.set_cpu_fallback(False)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    torch.set_num_threads(config.get('threads', 4))
    started = time.perf_counter()
    profile = config.get('profile') or {}
    package = config['package']
    runtime = None
    close = None
    plan = config.get('trace_plan') or {'steps': [], 'kernels': {}}
    steps = plan['steps']
    entry = config.get('entry', 'forward')
    try:
        save(directory/'phase.json', {'phase': 'loading'})
        if profile.get('kind', 'native') == 'native':
            from fxbex.execution_fxb import ExecutionFXB, read_execution_plan
            plan = read_execution_plan(package)
            recipe = plan['entries'][entry]
            steps = recipe['steps']
            inputs = {}
            for name in recipe['inputs']:
                spec = plan['tensors'][name]
                shape, stride = spec['shape'], spec['stride']
                elements = 1 + sum((n - 1) * s for n, s in zip(shape, stride))
                dtype = getattr(torch, spec.get('index_input_dtype', spec['dtype']).removeprefix('torch.'))
                if elements * torch.empty((), dtype=dtype).element_size() > 512 * 1024**2:
                    raise ValueError('Synthetic input exceeds 512 MiB; supply a bounded host profile')
                fill = profile.get('fills', {}).get(name, 0)
                bounds = spec.get('value_range') or {}
                fill = max(fill, bounds.get('min', fill))
                inputs[name] = torch.empty_strided(shape, stride, dtype=dtype).fill_(fill)
            runtime = ExecutionFXB(package, weights=profile.get('weights'))
            runtime.__enter__()
            close = lambda: runtime.__exit__(None, None, None)
            call = lambda: runtime.run(entry, inputs, output_device='cpu')
            reset = runtime.reset
            input_scope = {'kind': 'synthetic constant tensors', 'fills': {k: profile.get('fills', {}).get(k, 0) for k in inputs},
                           'shapes': {k: list(v.shape) for k, v in inputs.items()}}
        elif profile.get('kind') == 'predict':
            from fxbex.runtime import Session
            runtime = Session(package, weights_dir=profile.get('weights_dir'), report_dir=directory/'runtime')
            runtime.__enter__()
            close = lambda: runtime.__exit__(None, None, None)
            # Adapter-level call avoids the runtime's per-request profiler during timing.
            request_number = 0
            def call():
                nonlocal request_number
                request_number += 1
                inputs = json.loads(json.dumps(profile['inputs']))
                for key, value in inputs.items():
                    if isinstance(value, str):
                        inputs[key] = value.replace('{run_dir}', str(directory)).replace('{request}', str(request_number))
                for key, member in profile.get('asset_inputs', {}).items():
                    asset = (runtime.root/member).resolve()
                    if not asset.is_relative_to(runtime.root.resolve()) or not asset.is_file():
                        raise ValueError('Invalid host-configured package sample asset')
                    inputs[key] = str(asset)
                return runtime.adapter.predict(inputs)
            reset = lambda: None
            input_scope = {'kind': 'host configured predict input', 'inputs': profile['inputs'],
                           'adapter_instrumentation': 'adapter may retain its own instrumentation'}
        else:
            raise ValueError('Unknown host benchmark profile kind')
        load_s = time.perf_counter() - started
        sync = lambda: sdk.current_stream(torch.device('furiosa:0')).synchronize()
        def timed():
            before = time.perf_counter_ns()
            result = call()
            sync()
            elapsed = time.perf_counter_ns() - before
            del result
            return elapsed / 1e6
        save(directory/'phase.json', {'phase': 'first'})
        first_ms = timed()
        samples = []
        save(directory/'phase.json', {'phase': 'warm'})
        for _ in range(config['repeats']):
            if profile.get('reset_between_requests', True):
                reset()
                sync()
            samples.append(timed())
        save(directory/'timing.json', {'load_s': load_s, 'first_ms': first_ms, 'warm_ms': samples})
        # SMI cannot observe a sub-millisecond request reliably. Keep its sustained
        # workload separate from the individual latency samples above.
        save(directory/'phase.json', {'phase': 'utilization'})
        util_started = time.perf_counter()
        util_calls = 0
        while time.perf_counter() - util_started < 3:
            if profile.get('reset_between_requests', True):
                reset()
            timed()
            util_calls += 1
        utilization = {'requests': util_calls, 'wall_s': time.perf_counter() - util_started,
                       'scope': 'separate sustained request loop for SMI/CPU sampling, including reset; not latency samples'}
        # Pruned EDFs exist only in merged Runnables and cannot use the per-step replay route.
        trace_steps = not bool(getattr(runtime, 'pruned', ()))
        os.environ['FXBX_TRACE_STEPS'] = '1' if trace_steps else '0'
        save(directory/'phase.json', {'phase': 'trace'})
        reset()
        sync()
        trace = directory/'trace.json'
        with Profiler(str(trace)):
            result = call()
            sync()
            del result
        events = json.loads(trace.read_bytes()).get('traceEvents', [])
        attribution = trace_summary(events, steps, entry)
        attribution['execution_mode'] = 'per_step_attribution' if trace_steps else 'actual_merged_replay'
        if not trace_steps:
            attribution['scope'] = 'Actual merged replay; pruned original EDFs prevent per-step correlation; missing attribution remains unknown'
        compute = [row for row, step in zip(attribution['steps'], steps)
                   if plan['kernels'][step['kernel']].get('execution_kind', 'npu_compute') == 'npu_compute'
                   or step.get('mapping_kind')=='recorded_macro_dispatch'] if steps else []
        confirmed = bool(compute) and all(r['npu_task_events'] > 0 for r in compute) and not attribution['cpu_route_events']
        attribution['coverage'] = {'status': 'confirmed' if confirmed else 'not_established',
                                   'expected_compute_steps': len(compute),
                                   'confirmed_compute_steps': sum(r['npu_task_events'] > 0 for r in compute)}
        omit_empty_step_metrics(attribution)
        from importlib.metadata import version
        return {'status': 'measured', 'source': 'hardware', 'package': package,
                'artifact_identity': config['artifact_identity'], 'component': config['component'], 'entry': entry,
                'load_s': load_s, 'first_ms': first_ms, 'warm_ms': samples,
                'warm_median_ms': statistics.median(samples),
                'warm_p95_ms': sorted(samples)[max(0, math.ceil(len(samples) * .95) - 1)],
                'warm_mean_ms': statistics.mean(samples),
                'input_scope': input_scope, 'cpu_fallback_enabled': sdk_config.get_cpu_fallback(),
                'runtime_dependencies': dependencies,
                'timing_scope': ('whole package predict (includes adapter preprocessing/output)' if profile.get('kind') == 'predict' else 'selected native entry') + '; fresh SDK process; load separate; synchronized request including host/H2D/D2H; outer profiling off for first/warm',
                'cold_scope': 'first request after load, OS/checkpoint caches not flushed',
                'reset_between_requests': profile.get('reset_between_requests', True),
                'utilization_workload': utilization,
                'trace': attribution, 'trace_sha256': sha256(trace.read_bytes()).hexdigest(),
                'versions': {p: version(p) for p in ('torch', 'furiosa-torch', 'furiosa-tcc')},
                'numerical_acceptance': 'not evaluated by performance measurement'}
    finally:
        save(directory/'phase.json', {'phase': 'cleanup'})
        if close:
            close()


def main():
    directory = Path(sys.argv[1])
    try:
        value = run(json.loads((directory/'request.json').read_text()), directory)
        code = 0
    except BaseException as error:
        (directory/'failure.txt').write_text(traceback.format_exc())
        value = {'status': 'failed', 'error': str(error), 'error_type': type(error).__name__}
        code = 1
    save(directory/'result.json', value)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
