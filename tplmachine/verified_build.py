"""Producer-owned compile, package and independent runtime qualification."""
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class VerifiedBuildError(RuntimeError):
    def __init__(self, message, report_path):
        super().__init__(message + '; evidence=' + str(report_path))
        self.report_path = str(report_path)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _write(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def _run_worker(spec, timeout):
    lease = None
    if os.environ.get('FXBEX_NPU_LOCK_FD') is not None:
        from fxbex.settings import inherited_lease_fd
        lease = inherited_lease_fd()
    worker = Path(__file__).with_name('verified_worker.py')
    with (spec.parent / 'replay.log').open('w') as log:
        process = subprocess.Popen([sys.executable, str(worker), str(spec)], stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True, pass_fds=() if lease is None else (lease,))
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            failure = TimeoutError('Independent FXB replay timed out')
            failure.completion_known = False
            try:
                try:os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:pass
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:pass
                    process.wait(timeout=5)
            except BaseException as cleanup:
                failure.worker_reaped = process.poll() is not None
                raise failure from cleanup
            failure.worker_reaped = True
            raise failure
    path = spec.parent / 'replay.json'
    result = json.loads(path.read_text()) if path.exists() else {}
    if code or result.get('status') != 'verified':
        raise RuntimeError('Independent FXB replay failed: ' + str(result.get('error', f'exit={code}')))
    return result


def _qualification_receipt(root, candidate, plan, files, replay, atol, rtol):
    """Publish a bounded receipt from producer evidence, not a second validator."""
    from fxbex.checkpoint import SafeTensorWeights
    from fxbex.qualification import SCHEMA, qualification_bindings
    from . import __version__
    external = any(s['kind'] in ('parameter', 'buffer') for s in plan['tensors'].values())
    bindings = qualification_bindings(candidate, plan, SafeTensorWeights(root / 'weights') if external else {})
    calls = replay.get('calls', [])
    trace = root / 'qualification-trace.json'
    if (replay.get('qualification_bindings') != bindings or not calls
            or replay.get('fixture_readonly_checks') is not True
            or any(c.get('fixture_readonly_checks') is not True or c.get('cpu_routes') != 0 for c in calls)
            or not trace.is_file() or _sha(trace) != replay.get('trace_sha256')):
        raise ValueError('Independent replay did not supply matching qualification evidence')
    canonical = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return {'schema': SCHEMA, 'status': 'verified', 'route': 'tcl_static',
            'producer': {'name': 'TCLMachine', 'version': __version__, 'source_sha256': _sha(__file__)},
            'bindings': bindings,
            'scope': {'kind': 'fixed_shape_fixtures', 'entries': ['forward'], 'output_devices': ['cpu'], 'atol': atol, 'rtol': rtol,
                      'fixtures_sha256': canonical({n: d for n, d in files.items() if n.startswith(('input-', 'expected-'))}),
                      'effects': 'read-only inputs checked for provided fixtures; not universal alias or mutation proof'},
            'evidence': {'replay_sha256': _sha(root / 'replay.json'), 'trace_sha256': replay['trace_sha256'],
                         'call_count': len(calls), 'cpu_routes': 0, 'fixture_readonly_checks': True}}


def build_verified_model(model, example_inputs, output, *, validation_inputs, atol, rtol,
                         repeats=3, replay_timeout=600, compile_workers=2,
                         state_inputs=None, state_updates=None, user_output_indices=None,
                         source_metadata=None, artifact_root=None):
    """Return only after compiler-free fresh-process fxbX replay and NPU evidence.

    validation_inputs contains changed external-input tuples (state arguments
    omitted). Geometry is fixed. Tolerances are explicit caller policy. Existing
    export_model remains the low-level, unqualified research API.
    """
    import torch
    from safetensors.torch import save_file
    from .execution_plan import export_model
    from fxbex.execution_fxb import read_execution_plan
    output = Path(output).absolute()
    if output.suffix != '.fxb' or output.exists() or output.is_symlink():
        raise ValueError('Expected a new .fxb output path')
    if type(repeats) is not int or repeats < 1 or not math.isfinite(replay_timeout) or replay_timeout <= 0:
        raise ValueError('Positive repeats and replay timeout required')
    if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in (atol, rtol)):
        raise ValueError('Explicit finite nonnegative atol/rtol required')
    if not isinstance(model, torch.nn.Module) or any(m.training for m in model.modules()):
        raise ValueError('A frozen eval nn.Module is required')
    values = dict(model.named_parameters(remove_duplicate=False)) | dict(model.named_buffers(remove_duplicate=False))
    if any(t.requires_grad for t in values.values()):
        raise ValueError('Freeze parameters and buffers before building')
    versions = {n: t._version for n, t in values.items()}
    examples = tuple(example_inputs)
    state_inputs, state_updates = dict(state_inputs or {}), dict(state_updates or {})
    if (set(state_inputs.values()) != set(state_updates) or len(set(state_inputs.values())) != len(state_inputs)
            or any(type(i) is not int or not 0 <= i < len(examples) for i in state_inputs)):
        raise ValueError('Invalid state bindings')
    def check_inputs(inputs):
        if any(not isinstance(t, torch.Tensor) or t.device.type != 'cpu' or t.requires_grad or not t.is_contiguous() for t in inputs):
            raise ValueError('Validation requires flat contiguous frozen CPU tensors')
    check_inputs(examples)
    for index in state_inputs:
        if torch.count_nonzero(examples[index]).item():
            raise ValueError('State examples must match the zero-initialized runtime contract')
    external = tuple(t for i, t in enumerate(examples) if i not in state_inputs)
    variants = [tuple(item) for item in validation_inputs]
    if len(variants) + repeats + 2 > 256:
        raise ValueError('Qualification batch is limited to 256 calls')
    changed = False
    for variant in variants:
        check_inputs(variant)
        if len(variant) != len(external) or any(a.shape != b.shape or a.dtype != b.dtype or a.stride() != b.stride() for a, b in zip(variant, external)):
            raise ValueError('Changed inputs must retain the external shape/dtype/stride contract')
        changed |= any(not torch.equal(a, b) for a, b in zip(variant, external))
    if external and not changed:
        raise ValueError('At least one genuinely changed input is required')
    output.parent.mkdir(parents=True, exist_ok=True)
    root = output.parent / (output.name + '.verified')
    root.mkdir(mode=0o700, exist_ok=False)
    report_path = root / 'result.json'
    report = {'schema': 'tclmachine.verified-build.v1', 'status': 'building', 'stage': 'export',
              'output': str(output), 'owner': 'TCLMachine', 'producer_source_sha256': _sha(__file__), 'atol': atol, 'rtol': rtol,
              'scope': 'caller-supplied fixed-shape fixtures; not arbitrary input/model support'}
    started = time.monotonic()
    _write(report_path, report)
    try:
        candidate = root / 'candidate.fxb'
        report['build'] = export_model(model, examples, candidate, compile_workers=compile_workers,
                                       state_inputs=state_inputs, state_updates=state_updates,
                                       user_output_indices=user_output_indices, source_metadata=source_metadata,
                                       artifact_root=artifact_root)
        plan = read_execution_plan(candidate)
        report['stage'] = 'reference_and_weights'
        _write(report_path, report)
        files = {}
        def save(tensor, relative):
            path = root / relative
            save_file({'value': tensor.detach()}, str(path))
            files[relative] = _sha(path)
            return relative
        weights = root / 'weights'; weights.mkdir()
        weight_map = {}
        targets = sorted({s['target'] for s in plan['tensors'].values() if s['kind'] in ('parameter', 'buffer')})
        # Write one tensor at a time; do not clone a complete checkpoint on CPU.
        for i, target in enumerate(targets):
            if target not in values:
                raise ValueError('Missing frozen producer weight/buffer: ' + target)
            tensor = values[target]
            if tensor.device.type != 'cpu' or not tensor.is_contiguous():
                raise ValueError('Streaming validation weights require contiguous CPU tensors')
            name = f'{i:06d}.safetensors'
            save_file({target: tensor.detach()}, str(weights / name))
            files['weights/' + name] = _sha(weights / name)
            weight_map[target] = name
        _write(weights / 'model.safetensors.index.json', {'weight_map': weight_map})
        files['weights/model.safetensors.index.json'] = _sha(weights / 'model.safetensors.index.json')
        calls = []
        inputs_sequence = [external] + variants
        # Repeat the final input, then reset and replay the first input again.
        inputs_sequence += [inputs_sequence[-1]] * repeats
        schedule = [(x, i == 0) for i, x in enumerate(inputs_sequence)] + [(external, True)]
        state = {}
        expected_count = None
        for i, (inputs, reset) in enumerate(schedule):
            if reset:
                state = {name: torch.zeros_like(examples[index]) for index, name in state_inputs.items()}
            iterator = iter(inputs)
            args = tuple(state[state_inputs[j]] if j in state_inputs else next(iterator).clone() for j in range(len(examples)))
            input_versions = [t._version for t in args]
            with torch.no_grad():
                raw = model(*args)
            if any(t._version != version for t, version in zip(args, input_versions)):
                raise ValueError('CPU reference changed a read-only input/state tensor')
            raw = (raw,) if isinstance(raw, torch.Tensor) else tuple(raw)
            if any(not isinstance(t, torch.Tensor) or t.device.type != 'cpu' or not t.is_contiguous() for t in raw):
                raise ValueError('CPU reference must have flat contiguous tensor outputs')
            if expected_count is not None and len(raw) != expected_count:
                raise ValueError('CPU output arity changed')
            expected_count = len(raw)
            visible = list(user_output_indices) if user_output_indices is not None else [j for j in range(len(raw)) if j not in state_updates.values()]
            if not visible or any(type(j) is not int or not 0 <= j < len(raw) for j in visible + list(state_updates.values())):
                raise ValueError('Invalid visible output/state update indices')
            state = {name: raw[j].detach().clone() for name, j in state_updates.items()}
            calls.append({'reset': reset,
                          'inputs': [save(t, f'input-{i:04d}-{j:03d}.safetensors') for j, t in enumerate(inputs)],
                          'expected': [save(raw[j], f'expected-{i:04d}-{k:03d}.safetensors') for k, j in enumerate(visible)]})
        if any(t._version != versions[n] for n, t in values.items()):
            raise ValueError('Producer state changed during capture/reference calculation')
        files[candidate.name] = _sha(candidate)
        worker = Path(__file__).with_name('verified_worker.py')
        spec = {'fxb': candidate.name, 'files': files, 'calls': calls, 'atol': atol, 'rtol': rtol}
        spec_path = root / 'replay-spec.json'; _write(spec_path, spec)
        report.update(stage='independent_replay', artifacts=files, replay_spec_sha256=_sha(spec_path),
                      worker_sha256=_sha(worker))
        _write(report_path, report)
        replay = _run_worker(spec_path, replay_timeout)
        # Evidence remains bound to the exact package/weights/fixtures that were replayed.
        for name, digest in files.items():
            if _sha(root / name) != digest:
                raise ValueError('Artifact changed during validation: ' + name)
        if _sha(spec_path) != report['replay_spec_sha256'] or _sha(worker) != report['worker_sha256']:
            raise ValueError('Replay specification/worker changed')
        receipt = _qualification_receipt(root, candidate, plan, files, replay, atol, rtol)
        receipt_path = root / 'qualification.json'; _write(receipt_path, receipt)
        report.update(status='verified', stage='complete', replay=replay, fxb_sha256=files[candidate.name],
                      qualification=str(receipt_path), qualification_sha256=_sha(receipt_path),
                      seconds=time.monotonic() - started)
        _write(report_path, report)
        # link is atomic and never overwrites an existing published output.
        os.link(candidate, output)
        return report
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc), seconds=time.monotonic() - started)
        for field in ('completion_known', 'worker_reaped'):
            if hasattr(exc, field):report[field] = getattr(exc, field)
        _write(report_path, report)
        raise VerifiedBuildError(str(exc), report_path) from exc
