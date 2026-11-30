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

def write_plan_weights(plan, model, destination):
    """Write just the plan's external checkpoint tensors in bounded shards."""
    from safetensors.torch import save_file

    values = dict(model.named_parameters(remove_duplicate=False)) | dict(model.named_buffers(remove_duplicate=False))
    targets = {}
    for spec in plan['tensors'].values():
        if spec['kind'] in ('parameter', 'buffer'):
            signature = tuple(spec['shape']), spec['dtype'], tuple(spec['stride'])
            if targets.setdefault(spec['target'], signature) != signature:
                raise ValueError('Conflicting external tensor contract: ' + spec['target'])
    for target, signature in targets.items():
        tensor = values.get(target)
        if tensor is None:
            raise ValueError('Missing frozen producer weight/buffer: ' + target)
        if (tensor.device.type != 'cpu' or tensor.requires_grad or not tensor.is_contiguous()
                or (tuple(tensor.shape), str(tensor.dtype).removeprefix('torch.'), tuple(tensor.stride())) != signature):
            raise ValueError('External weight or buffer differs from its frozen CPU contract: ' + target)

    destination = Path(destination)
    destination.mkdir()
    weight_map = {}
    shard = {}
    shard_bytes = 0
    sequence = 0
    shard_limit = 64 << 20

    def save_shard():
        nonlocal sequence, shard_bytes
        name = f'{sequence:06d}.safetensors'
        save_file(shard, str(destination / name))
        weight_map.update(dict.fromkeys(shard, name))
        shard.clear()
        shard_bytes = 0
        sequence += 1

    for target in sorted(targets):
        tensor = values[target].detach()
        size = tensor.numel() * tensor.element_size()
        if shard and shard_bytes + size > shard_limit:
            save_shard()
        # Safetensors rejects shared backing storage within one file.
        shard[target] = tensor.clone() if size <= shard_limit else tensor
        shard_bytes += size
    if shard:
        save_shard()
    if weight_map:
        _write(destination / 'model.safetensors.index.json', {'weight_map': weight_map})
    return tuple(sorted(destination.iterdir()))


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
    """Publish a bounded receipt from producer evidence, not a second validator.

    The receipt says where the package was verified (artifact and platform bindings) and over what scope.
    A consumer on another platform still runs the package; the receipt only tells it where it was verified."""
    from fxbex.checkpoint import SafeTensorWeights
    from fxbex.qualification import SCHEMA, qualification_bindings
    from . import __version__
    external = any(s['kind'] in ('parameter', 'buffer') for s in plan['tensors'].values())
    bindings = qualification_bindings(candidate, plan, SafeTensorWeights(root / 'weights') if external else {})
    calls = replay.get('calls', [])
    if (replay.get('qualification_bindings') != bindings or not calls
            or any(c.get('cpu_routes') != 0 or not isinstance(c.get('trace_sha256'), str) for c in calls)):
        raise ValueError('Independent replay did not supply matching qualification evidence')
    traces = {c['trace']: c['trace_sha256'] for c in calls}
    for name, digest in traces.items():
        if not (root / name).is_file() or _sha(root / name) != digest:
            raise ValueError('Independent replay did not supply matching qualification evidence')
    canonical = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return {'schema': SCHEMA, 'status': 'verified', 'route': 'tcl_static',
            'producer': {'name': 'TCLMachine', 'version': __version__, 'source_sha256': _sha(__file__)},
            'bindings': bindings,
            'scope': {'kind': 'fixed_shape_fixtures', 'entries': ['forward'], 'output_devices': ['cpu'], 'atol': atol, 'rtol': rtol,
                      'fixtures_sha256': canonical({n: d for n, d in files.items() if n.startswith(('input-', 'expected-'))}),
                      'effects': 'outputs compared with the CPU reference for the provided fixtures; no alias or mutation proof'},
            'evidence': {'replay_sha256': _sha(root / 'replay.json'), 'traces_sha256': canonical(traces),
                         'call_count': len(calls), 'cpu_routes': 0}}


def build_verified_model(model, example_inputs, output, *, validation_inputs, atol, rtol,
                         repeats=3, replay_timeout=600, compile_workers=2,
                         state_inputs=None, state_updates=None, user_output_indices=None,
                         source_metadata=None, artifact_root=None, output_layout='preserve',
                         preserve_layer_norm=False, ordered_layer_norm=False, confidence_features=False,
                         fp32_tile_mib=128,stable_topk=False,
                         region_fusion='whole',region_compile_limit=8):
    """Return only after compiler-free fresh-process fxbX replay and NPU evidence.

    validation_inputs contains changed external-input tuples (state arguments
    omitted). Geometry is fixed. Tolerances are explicit caller policy. Existing
    export_model remains the low-level, unqualified research API.
    Layout and LayerNorm policies are shared by validation and plan admission.
    Partial region fusion also runs through this independent replay gate.
    """
    import torch
    from safetensors.torch import save_file
    from .execution_plan import export_model
    from fxbex.execution_fxb import read_execution_plan
    output = Path(output).absolute()
    if output.suffix not in ('.fxbx', '.fxb') or output.exists() or output.is_symlink():
        raise ValueError('Expected a new .fxbx or .fxb output path')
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
    if output_layout not in ('preserve', 'contiguous'):
        raise ValueError('output_layout must be preserve or contiguous')
    if output_layout == 'contiguous' and (state_inputs or state_updates):
        raise ValueError('contiguous output layout requires a stateless export')
    if type(preserve_layer_norm) is not bool:
        raise ValueError('preserve_layer_norm must be bool')
    if type(ordered_layer_norm) is not bool or ordered_layer_norm and not preserve_layer_norm:
        raise ValueError('ordered_layer_norm requires preserve_layer_norm=True')
    if type(confidence_features) is not bool:
        raise ValueError('confidence_features must be bool')
    if type(stable_topk) is not bool:
        raise ValueError('stable_topk must be bool')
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
        report['stage']='normalization_validation'
        _write(report_path,report)
        from .graph_capture import capture_for_export, canonicalize_contiguous_outputs
        from .edf_export import bind_exported
        normalized=capture_for_export(model,examples,preserve_layer_norm=preserve_layer_norm)
        validated, layout_changes = (canonicalize_contiguous_outputs(normalized)
                                     if output_layout == 'contiguous' else (normalized, []))
        bind_exported(validated,examples)  # Reject observable mutation before real CPU evaluation.
        with torch.no_grad(),torch.random.fork_rng(devices=[]):
            rng=torch.get_rng_state()
            expected=model(*examples)
            torch.set_rng_state(rng)
            actual=validated.module()(*examples)
        expected=(expected,) if isinstance(expected,torch.Tensor) else tuple(expected)
        actual=(actual,) if isinstance(actual,torch.Tensor) else tuple(actual)
        if len(actual)!=len(expected):raise ValueError('Normalization changed output arity')
        report['normalization_validation']={'status':'checking','scope':'CPU source versus normalized graph before compilation',
            'atol':atol,'rtol':rtol,'outputs':[],
            'preserve_layer_norm':preserve_layer_norm,
            'output_layout':{'policy':output_layout,'copies':layout_changes}}
        for a,b in zip(actual,expected):
            if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor) or a.device.type!='cpu' or b.device.type!='cpu':
                raise ValueError('Normalization validation needs flat CPU tensor outputs')
            report['normalization_validation']['outputs'].append({'shape':list(b.shape),'dtype':str(b.dtype)})
            try:torch.testing.assert_close(a,b,atol=atol if b.is_floating_point() else 0,
                    rtol=rtol if b.is_floating_point() else 0,equal_nan=True)
            except AssertionError:
                report['normalization_validation']['status']='failed'
                raise
        if any(t._version!=versions[n] for n,t in values.items()):raise ValueError('Producer state changed during normalization validation')
        report['normalization_validation']['status']='passed'
        del actual,expected
        metadata=dict(source_metadata or {})
        metadata.setdefault('architecture',type(model).__module__+'.'+type(model).__qualname__)
        report['stage']='export'
        _write(report_path,report)
        def validate_prepared(program):
            report['stage'] = 'prepared_validation'
            report['prepared_validation'] = {'status': 'checking', 'fixtures': 0}
            _write(report_path, report)
            prepared = program.module()
            with torch.no_grad(), torch.random.fork_rng(devices=[]):
                for external_inputs in [external] + variants:
                    remaining = iter(external_inputs)
                    inputs = tuple(examples[i].clone() if i in state_inputs else next(remaining).clone()
                                   for i in range(len(examples)))
                    rng = torch.get_rng_state()
                    expected = model(*inputs)
                    torch.set_rng_state(rng)
                    actual = prepared(*inputs)
                    expected = (expected,) if isinstance(expected, torch.Tensor) else tuple(expected)
                    actual = (actual,) if isinstance(actual, torch.Tensor) else tuple(actual)
                    if len(actual) != len(expected):
                        raise ValueError('Prepared graph changed output arity')
                    for a, b in zip(actual, expected):
                        torch.testing.assert_close(a, b, atol=atol if b.is_floating_point() else 0,
                                                   rtol=rtol if b.is_floating_point() else 0, equal_nan=False)
                    report['prepared_validation']['fixtures'] += 1
            if any(t._version != versions[n] for n, t in values.items()):
                raise ValueError('Producer state changed during prepared graph validation')
            report['prepared_validation']['status'] = 'passed'
            report['stage'] = 'export'
            _write(report_path, report)
            return dict(report['prepared_validation'])

        candidate = root / 'candidate.fxb'
        report['build'] = export_model(normalized, examples, candidate, compile_workers=compile_workers,
                                       state_inputs=state_inputs, state_updates=state_updates,
                                       user_output_indices=user_output_indices, source_metadata=metadata,
                                       artifact_root=artifact_root,output_layout=output_layout,
                                       preserve_layer_norm=preserve_layer_norm,
                                       ordered_layer_norm=ordered_layer_norm,
                                       confidence_features=confidence_features,fp32_tile_mib=fp32_tile_mib,
                                       stable_topk=stable_topk,prepared_validator=validate_prepared,
                                       region_fusion=region_fusion,region_compile_limit=region_compile_limit)
        plan = read_execution_plan(candidate)
        report['stage'] = 'reference_and_weights'
        _write(report_path, report)
        files = {}
        def save(tensor, relative):
            path = root / relative
            save_file({'value': tensor.detach()}, str(path))
            files[relative] = _sha(path)
            return relative
        for path in write_plan_weights(plan, model, root / 'weights'):
            files[path.relative_to(root).as_posix()] = _sha(path)
        calls = []
        inputs_sequence = [external] + variants
        # Repeat the final input, then reset and replay the first input again.
        inputs_sequence += [inputs_sequence[-1]] * repeats
        schedule = [(x, i == 0) for i, x in enumerate(inputs_sequence)] + [(external, True)]
        state = {}
        expected_count = None
        packed_outputs = {change['index'] for change in layout_changes}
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
            raw = tuple(t.contiguous() if j in packed_outputs and isinstance(t, torch.Tensor) else t
                        for j, t in enumerate(raw))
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
        if report.get('stage') == 'prepared_validation':
            report['prepared_validation']['status'] = 'failed'
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc),
                      error_code=getattr(exc, 'code', None), seconds=time.monotonic() - started)
        for field in ('completion_known', 'worker_reaped'):
            if hasattr(exc, field):report[field] = getattr(exc, field)
        _write(report_path, report)
        raise VerifiedBuildError(str(exc), report_path) from exc
