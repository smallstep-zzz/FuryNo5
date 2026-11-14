"""One guarded native FXB fixture; never a whole-model acceptance run.

Use an immutable producer/consumer snapshot with producer/consumer symlinks and
source-manifest.json. The prepared phase is a frozen buffer, not runtime data.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import torch

os.environ['FXBX_TRACE_STEPS'] = '1'
os.environ.setdefault('RAYON_NUM_THREADS', '5')


class BoundedTrigFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('phase', torch.linspace(-16, 16, 1024).reshape(1, 16, 64))

    def forward(self, x):
        phase = self.phase.clone()
        return x + phase.sin(), x + phase.cos()


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def identity(snapshot):
    import fxbx, fxbex, tclmachine, tplmachine
    expected = {'fxbx': (snapshot/'consumer/fxbx').resolve(), 'fxbex': (snapshot/'consumer/fxbex').resolve(),
                'tplmachine': (snapshot/'producer/tplmachine').resolve(), 'tclmachine': (snapshot/'producer/tclmachine').resolve()}
    observed = {module.__name__: Path(module.__file__).resolve().parent for module in (fxbx, fxbex, tclmachine, tplmachine)}
    assert observed == expected, (observed, expected)
    manifest_path = snapshot/'source-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    for relative, expected_sha in manifest['files'].items():
        assert sha(snapshot/'producer'/relative) == expected_sha, relative
    consumer = {str(path.relative_to(snapshot/'consumer')): sha(path)
                for package in ('fxbx', 'fxbex') for path in (snapshot/'consumer'/package).rglob('*.py')}
    return {'module_paths': {key: str(path) for key, path in observed.items()},
            'producer_manifest_sha256': sha(manifest_path), 'producer_tree_sha256': manifest['tree_sha256'],
            'consumer_python_sha256': hashlib.sha256(json.dumps(consumer, sort_keys=True).encode()).hexdigest(),
            'probe_sha256': sha(__file__)}


def run(root, snapshot, *, resume=False):
    from tplmachine.fxb_export.model_export import build_model
    from fxbx import GraphFXB
    import furiosa.torch as sdk
    import furiosa.torch.compiler as compiler
    from furiosa.torch import config
    from furiosa.torch.profiler import Profiler
    from fxbex.execution_fxb import read_execution_plan
    from fxbex.native_fxb import validate_native
    from tplmachine.evidence import execution_plan_coverage
    root.mkdir(parents=True, exist_ok=resume)
    pinned = identity(snapshot)
    os.environ['TCLMACHINE_ARTIFACT_ROOT'] = str(root/'artifacts')
    config.set_cpu_fallback(False)
    assert config.get_cpu_fallback() is False
    model = BoundedTrigFixture().eval().requires_grad_(False)
    x = torch.linspace(-.5, .5, 1024).reshape(1, 16, 64)
    variants = [(x,), (x+.125,), (-x,), (x.roll(7, dims=-1),)]
    output = root/'bounded-trig.fxb'
    started = time.monotonic()
    if resume:
        envelope = json.loads((root/'build-envelope.json').read_text())
        assert sha(output) == envelope['result']['fxb_sha256'], 'retained FXB changed'
    else:
        envelope = build_model(model, output, example_inputs=variants[0], concurrency=1,
            source_metadata={'architecture': 'BoundedTrigFixture', 'scope': 'small frozen-phase generic bounded-trig fixture'},
            verification={'validation_inputs': variants[1:], 'atol': 3e-6, 'rtol': 3e-6,
                          'repeats': 2, 'replay_timeout': 36000})
        write(root/'build-envelope.json', envelope)
    assert envelope['status'] == 'verified', envelope
    replay = envelope['result']['replay']
    assert replay['producer_imports'] == [] and replay['compile_attempts'] == []
    assert all(call['cpu_routes'] == 0 for call in replay['calls'])
    gates = {}
    for command in ('show', 'inspect'):
        log = root/f'fxb-{command}.txt'
        with log.open('w') as stream:
            completed = subprocess.run(['fxb', command, str(output)], stdout=stream, stderr=subprocess.STDOUT)
        gates[command] = {'returncode': completed.returncode, 'path': str(log), 'sha256': sha(log)}
        assert completed.returncode == 0, gates[command]
    native = validate_native(output, verify_official=True)
    plan = read_execution_plan(output)
    write(root/'native-readback.json', native); write(root/'execution-plan-readback.json', plan)
    assert native['format_version'] == 2 and native['weightless']
    assert plan['schema'] == 'tclmachine.execution-plan.v2', plan['schema']
    guards = plan['frozen_buffer_guards']
    assert len(guards) == 1 and guards[0]['target'] == 'phase', guards
    assert guards[0]['shape'] == [1, 16, 64] and guards[0]['dtype'] == 'float32'
    produced = json.loads(Path(envelope['result']['build']['plan']).read_text())
    receipts = []
    for key, kernel in produced['kernels'].items():
        contract_path = Path(kernel['edf_path']).parent/'contract.json'
        contract = json.loads(contract_path.read_text())
        if contract['source_identity'].get('kind') == 'public-bounded-cody-waite-trig':
            assert contract['required_frozen_buffer_guards'] == guards
            receipts.append({'kernel': key, 'operation': contract['source_identity']['operation'],
                             'edf_sha256': kernel['edf_sha256'], 'contract_path': str(contract_path)})
    assert {row['operation'] for row in receipts} == {'sin', 'cos'}, receipts
    weights = model.state_dict()
    assert set(weights) == {'phase'}
    with torch.no_grad():references = [model(*values) for values in variants]
    attempts = {'compile': 0, 'subprocess': 0}
    def no_compile(*args, **kwargs):
        attempts['compile'] += 1; raise AssertionError('readback/negative guard may not compile')
    def no_subprocess(*args, **kwargs):
        attempts['subprocess'] += 1; raise AssertionError('readback/negative guard may not spawn a compiler')
    readbacks = []
    for reload_index in range(2):
        trace = root/f'readback-{reload_index}.json'
        with patch.object(compiler, 'compile', no_compile), patch.object(torch, 'compile', no_compile), patch.object(subprocess, 'Popen', no_subprocess):
            with GraphFXB(output, weights=weights) as runtime:
                with Profiler(str(trace)):
                    actuals = []
                    for values in variants:
                        outputs = runtime.predict(values)
                        sdk.current_stream(torch.device('furiosa:0')).synchronize()
                        actuals.append(outputs)
        errors = []
        for actual, reference in zip(actuals, references):
            assert len(actual) == len(reference) == 2
            errors.append([])
            for value, expected in zip(actual, reference):
                torch.testing.assert_close(value, expected, atol=3e-6, rtol=3e-6)
                errors[-1].append(float((value.double()-expected.double()).abs().max()))
        events = json.loads(trace.read_text())['traceEvents']
        coverage = execution_plan_coverage(plan, events)
        cpu = sum('run_by_cpu' in event.get('name', '') or 'cpu_fallback' in event.get('name', '').lower() for event in events)
        assert coverage['expected_compute_graphs'] > 0 and coverage['unknown_graphs'] == 0 and cpu == 0, coverage
        assert config.get_cpu_fallback() is False
        readbacks.append({'reload': reload_index, 'calls': len(variants), 'changed_input_calls': 3,
                          'max_abs': errors, 'coverage': coverage, 'cpu_routes': cpu,
                          'npu_task_events': sum('::Task::execution_plan::' in event.get('name', '') for event in events),
                          'trace': str(trace), 'trace_sha256': sha(trace)})
    changed = {key: value.clone() for key, value in weights.items()}
    changed['phase'] = changed['phase'].roll(1, dims=-1)
    assert changed['phase'].shape == weights['phase'].shape and not torch.equal(changed['phase'], weights['phase'])
    negative_counts = {'npu_program_construction': 0, 'predict': 0}
    def no_program(*args, **kwargs):
        negative_counts['npu_program_construction'] += 1; raise AssertionError('changed frozen buffer must reject before NPU construction')
    def no_predict(*args, **kwargs):
        negative_counts['predict'] += 1; raise AssertionError('changed frozen buffer must reject before execution')
    rejected = None
    with patch.object(compiler, 'compile', no_compile), patch.object(torch, 'compile', no_compile), patch.object(subprocess, 'Popen', no_subprocess), patch.object(sdk, 'Runnable', no_program), patch.object(GraphFXB, 'predict', no_predict):
        try:
            with GraphFXB(output, weights=changed):
                raise AssertionError('changed same-shape specialized buffer was accepted')
        except Exception as error:
            assert 'Frozen buffer hash mismatch' in str(error), str(error)
            rejected = {'rejected': True, 'error_type': type(error).__name__, 'message': str(error)}
    assert negative_counts == {'npu_program_construction': 0, 'predict': 0}
    assert attempts == {'compile': 0, 'subprocess': 0}
    assert identity(snapshot) == pinned
    summary = {'status': 'verified', 'scope': 'one synthetic guarded native FXB; no whole HF model',
               'output': str(output), 'fxb_sha256': sha(output), 'wall_s': time.monotonic()-started,
               'native_format_version': 2, 'weightless': True, 'weights': 'external model.state_dict(), phase buffer only',
               'plan_schema': plan['schema'], 'frozen_buffer_guard_count': len(guards),
               'expected_compute_steps': readbacks[0]['coverage']['expected_compute_graphs'],
               'static_preparation_steps': readbacks[0]['coverage'].get('static_preparation_steps', []),
               'static_preparation_kernel_count': sum(kernel.get('execution_kind', 'npu_compute') == 'static_value_preparation' for kernel in plan['kernels'].values()),
               'official_readers': gates, 'bounded_trig_receipts': receipts,
               'independent_replay_calls': len(replay['calls']), 'producer_imports': [],
               'compile_attempts_readback': attempts, 'readbacks': readbacks,
               'negative_guard': rejected | negative_counts, 'source_identity': pinned}
    write(root/'summary.json', summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='read back the retained verified FXB without rebuilding')
    args = parser.parse_args()
    torch.set_num_threads(2)
    try:
        run(args.out.absolute(), args.snapshot.absolute(), resume=args.resume)
    except Exception as error:
        import traceback
        args.out.mkdir(parents=True, exist_ok=True)
        write(args.out/('failure-resume.json' if args.resume else 'failure.json'), {'status': 'failed', 'error_type': type(error).__name__, 'message': str(error)[-2000:]})
        (args.out/('failure-resume.txt' if args.resume else 'failure.txt')).write_text(traceback.format_exc())
        raise


if __name__ == '__main__':main()
