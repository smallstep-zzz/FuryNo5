"""Standalone fxbX replay; executed by filename, without importing the producer."""
import hashlib
import importlib.abc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch
from zipfile import ZipFile


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def trace_evidence(events, entry_name, entry, *, kernels=None, call_label=None):
    if call_label is not None:
        def bounds(event):
            ts, duration = event.get('ts'), event.get('dur', 0)
            if (type(ts) not in (int, float) or type(duration) not in (int, float)
                    or not math.isfinite(ts) or not math.isfinite(duration) or duration < 0):
                return None
            return ts, ts + duration
        frames = [e for e in events if e.get('name') == call_label and e.get('ph') == 'X']
        if len(frames) != 1:
            raise ValueError('Missing or ambiguous qualification call span: ' + call_label)
        frame = frames[0]
        interval = bounds(frame)
        if interval is None or 'dur' not in frame:
            raise ValueError('Invalid qualification call duration')
        low, high = interval
        events = [e for e in events if (interval := bounds(e)) is not None
                  and low <= interval[0] <= interval[1] <= high]
    expected = {f"execution_plan::{entry_name}::{i}::{s['kernel']}" for i, s in enumerate(entry['steps'])}
    constant = {f"execution_plan::{entry_name}::{i}::{s['kernel']}"
                for i, s in enumerate(entry['steps']) if not s['inputs']
                and (kernels or {}).get(s['kernel'], {}).get('execution_kind') == 'static_value_preparation'}
    spans = {e['name'] for e in events if e.get('name', '').startswith('execution_plan::')}
    tasks = {e['name'].split('::Task::', 1)[1] for e in events if '::Task::execution_plan::' in e.get('name', '')}
    cpu = sum('run_by_cpu' in e.get('name', '') for e in events)
    if cpu or spans != expected or not (expected - constant) <= tasks or not tasks <= expected:
        raise ValueError(f'Execution evidence incomplete: expected={sorted(expected)}, spans={sorted(spans)}, tasks={sorted(tasks)}, cpu_routes={cpu}')
    return {'npu_steps': sorted(tasks), 'constant_steps_without_task': sorted(constant - tasks), 'cpu_routes': cpu}


def _snapshot(tensor):
    import torch
    # Hash one CPU tensor at a time; do not retain a second full checkpoint.
    cpu = tensor.detach().cpu()
    raw = cpu.contiguous().reshape(-1).view(torch.uint8).numpy()
    return {'shape': list(tensor.shape), 'stride': list(tensor.stride()), 'dtype': str(tensor.dtype),
            'sha256': hashlib.sha256(memoryview(raw)).hexdigest()}


def _unchanged(tensor, before, torch):
    return _snapshot(tensor) == before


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
        from furiosa.torch.profiler import Profiler, RecordFunction
        from safetensors.torch import load_file
        from fxbex.execution_fxb import read_execution_plan
        plan = read_execution_plan(root / spec['fxb'])
        with ZipFile(root / spec['fxb']) as archive:
            merged_manifest = {}
            if 'merged/manifest.json' in archive.namelist():
                from fxbex.merged import embedded_manifest
                merged_manifest = embedded_manifest(archive)
        merged_count = len(merged_manifest.get('entries', {}).get('forward', []))
        import importlib.metadata
        report['runtime_versions'] = {n: importlib.metadata.version(n) for n in ('torch', 'fxbx', 'furiosa-torch')}
        report['runtime_source_sha256'] = file_sha(Path(__file__))
        from fxbex.qualification import qualification_bindings
        weights = fxbx.SafeTensorWeights(root / 'weights') if any(
            s['kind'] in ('parameter', 'buffer') for s in plan['tensors'].values()) else {}
        report['qualification_bindings'] = qualification_bindings(root / spec['fxb'], plan, weights)
        def forbidden(*args, **kwargs):
            report['compile_attempts'].append('compiler_or_subprocess')
            raise RuntimeError('Compilation and subprocesses are forbidden during replay')
        # Imports initialize the public SDK first. No model Python code is loaded.
        with patch.object(compiler, 'compile', forbidden), patch.object(torch, 'compile', forbidden), patch.object(subprocess, 'Popen', forbidden):
            report['stage'] = 'reload'
            weight_index = 'weights/model.safetensors.index.json'
            weights = fxbx.SafeTensorWeights(root / 'weights') if weight_index in spec['files'] else None
            runtime_cls = fxbx.ExecutionFXB if merged_count else fxbx.GraphFXB
            with runtime_cls(root / spec['fxb'], weights=weights) as runtime:
                if merged_count and runtime.merged_status.get('forward', {}).get('groups') != merged_count:
                    raise ValueError('Independent replay did not load all merged Runnables')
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
                    if merged_count:
                        merged_trace = root / f'merged-trace-{i:04d}.json'
                        with patch.dict(os.environ, {'FXBX_TRACE_STEPS': '0'}), Profiler(str(merged_trace)):
                            with RecordFunction('verified_merged_sequence', propagate=True):
                                merged = runtime.predict(inputs)
                        for left, right, name in zip(merged, actual, call['expected'], strict=True):
                            assert_output_close(left, right, atol=spec['atol'], rtol=spec['rtol'])
                            assert_output_close(left, tensor(name), atol=spec['atol'], rtol=spec['rtol'])
                        merged_events = json.loads(merged_trace.read_text())['traceEvents']
                        tasks = sum(event.get('name', '').endswith('::Task::verified_merged_sequence')
                                    for event in merged_events)
                        cpu = sum('run_by_cpu' in event.get('name', '') for event in merged_events)
                        if not tasks or cpu:
                            raise ValueError('Merged sequence lacks strict NPU execution evidence')
                        evidence['merged'] = {'groups': merged_count, 'npu_tasks': tasks,
                                              'cpu_routes': cpu, 'trace_sha256': file_sha(merged_trace)}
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
    # The official SDK's collector level must be selected before SDK import.
    os.environ['FURIOSA_TORCH_PROFILE'] = 'info'
    os.environ['FXBX_TRACE_STEPS'] = '1'
    os.environ['FURIOSA_REQUIRE_NPU'] = '1'
    result = replay(Path(sys.argv[1]).absolute())
    sys.exit(0 if result['status'] == 'verified' else 1)
