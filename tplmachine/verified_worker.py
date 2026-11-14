"""Standalone fxbX replay; executed by filename, without importing the producer."""
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def trace_evidence(events, entry_name, entry):
    expected = {f"execution_plan::{entry_name}::{i}::{s['kernel']}" for i, s in enumerate(entry['steps'])}
    constant = {f"execution_plan::{entry_name}::{i}::{s['kernel']}" for i, s in enumerate(entry['steps']) if not s['inputs']}
    spans = {e['name'] for e in events if e.get('name', '').startswith('execution_plan::')}
    tasks = {e['name'].split('::Task::', 1)[1] for e in events if '::Task::execution_plan::' in e.get('name', '')}
    cpu = sum('run_by_cpu' in e.get('name', '') for e in events)
    if cpu or spans != expected or not (expected - constant) <= tasks or not tasks <= expected:
        raise ValueError(f'Execution evidence incomplete: expected={sorted(expected)}, spans={sorted(spans)}, tasks={sorted(tasks)}, cpu_routes={cpu}')
    return {'npu_steps': sorted(tasks), 'constant_steps_without_task': sorted(constant - tasks), 'cpu_routes': cpu}


class ProducerBlocker(importlib.abc.MetaPathFinder):
    attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('tclmachine', 'tplmachine'):
            self.attempts.append(fullname)
            raise ImportError('Producer imports are forbidden during independent replay: ' + fullname)


def assert_output_close(output, reference, *, atol, rtol):
    import torch
    torch.testing.assert_close(output, reference,
                               atol=atol if reference.is_floating_point() else 0,
                               rtol=rtol if reference.is_floating_point() else 0, equal_nan=False)


def replay(spec_path):
    root = spec_path.parent
    spec = json.loads(spec_path.read_text())
    report = {'status': 'running', 'stage': 'integrity', 'calls': [], 'producer_imports': [], 'compile_attempts': []}
    result_path = root / 'replay.json'
    blocker = ProducerBlocker()
    blocker.attempts = []
    sys.meta_path.insert(0, blocker)
    try:
        for name, digest in spec['files'].items():
            if file_sha(root / name) != digest:
                raise ValueError('Validation input changed: ' + name)
        report['stage'] = 'runtime_import'
        import torch
        import fxbx
        import furiosa.torch.compiler as compiler
        from furiosa.torch.profiler import Profiler
        from safetensors.torch import load_file
        from fxbex.execution_fxb import read_execution_plan
        plan = read_execution_plan(root / spec['fxb'])
        import importlib.metadata
        report['runtime_versions'] = {n: importlib.metadata.version(n) for n in ('torch', 'fxbx', 'furiosa-torch')}
        report['runtime_source_sha256'] = file_sha(Path(__file__))
        def forbidden(*args, **kwargs):
            report['compile_attempts'].append('compiler_or_subprocess')
            raise RuntimeError('Compilation and subprocesses are forbidden during replay')
        # Imports initialize the public SDK first. No model Python code is loaded.
        with patch.object(compiler, 'compile', forbidden), patch.object(torch, 'compile', forbidden), patch.object(subprocess, 'Popen', forbidden):
            report['stage'] = 'reload'
            weight_index = 'weights/model.safetensors.index.json'
            weights = fxbx.SafeTensorWeights(root / 'weights') if weight_index in spec['files'] else None
            with fxbx.GraphFXB(root / spec['fxb'], weights=weights) as runtime:
                for i, call in enumerate(spec['calls']):
                    report['stage'] = f'call:{i}'
                    if call['reset']:
                        runtime.reset()
                    def tensor(name):
                        return load_file(str(root / name))['value']
                    inputs = tuple(tensor(name) for name in call['inputs'])
                    trace = root / f'trace-{i:04d}.json'
                    with Profiler(str(trace)):
                        actual = runtime.predict(inputs)
                    if len(actual) != len(call['expected']):
                        raise ValueError('Output arity differs from the CPU reference')
                    for output, name in zip(actual, call['expected']):
                        reference = tensor(name)
                        if output.shape != reference.shape or output.dtype != reference.dtype:
                            raise ValueError('Output shape/dtype differs from CPU reference')
                        assert_output_close(output, reference, atol=spec['atol'], rtol=spec['rtol'])
                    events = json.loads(trace.read_text())['traceEvents']
                    evidence = trace_evidence(events, 'forward', plan['entries']['forward'])
                    evidence['trace_sha256'] = file_sha(trace)
                    evidence['trace'] = trace.name
                    report['calls'].append(evidence)
        if blocker.attempts or report['compile_attempts']:
            raise ValueError('Independent replay attempted producer import or compilation')
        report.update(status='verified', stage='complete', producer_imports=blocker.attempts)
    except BaseException as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc), producer_imports=blocker.attempts)
        (root / 'replay-traceback.txt').write_text(traceback.format_exc())
    finally:
        sys.meta_path.remove(blocker)
        result_path.write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    os.environ['FXBX_TRACE_STEPS'] = '1'
    os.environ['FURIOSA_REQUIRE_NPU'] = '1'
    result = replay(Path(sys.argv[1]).absolute())
    sys.exit(0 if result['status'] == 'verified' else 1)
