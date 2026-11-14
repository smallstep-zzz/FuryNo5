"""Build one small native FXB through fxbX, then inspect and reload it publicly."""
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
os.environ.setdefault('RAYON_NUM_THREADS', '2')


class CommonFamilies(torch.nn.Module):
    def __init__(self):
        super().__init__()
        values = torch.arange(64).remainder(11).sub(5).float().div(16).reshape(8, 8)
        self.weight = torch.nn.Parameter(values, requires_grad=False)

    def forward(self, x):
        product = x.transpose(0, 1) @ self.weight
        padded = torch.nn.functional.pad(product, (0, 0, 0, 8))
        lower = padded.tril(-1) + torch.eye(16, 8, dtype=x.dtype)
        condition = torch.ones(16, 8, dtype=torch.bool).triu(1)
        selected = lower.masked_fill(condition, -float('inf'))
        return torch.ops.aten.alias.default(selected)


class SteppedFamilies(torch.nn.Module):
    def __init__(self):
        super().__init__()
        bias = torch.arange(512).remainder(5).sub(2).float().div(16).reshape(1, 16, 32)
        self.bias = torch.nn.Parameter(bias, requires_grad=False)

    def forward(self, x, rhs):
        base = x + self.bias
        destination = torch.ops.aten.slice.Tensor(base, 2, 1, 33, 3)
        source = torch.ops.aten.slice.Tensor(rhs, 2, 1, 33, 3)
        copied = torch.ops.aten.copy.default(destination, source)
        updated = torch.ops.aten.slice_scatter.default(base, copied, 2, 1, 33, 3)
        positions = torch.arange(16, dtype=torch.int64, device=x.device)
        positions = positions.view(1, 1, 16).expand(3, 1, 16).unsqueeze(-1).float()
        return torch.ops.aten.alias.default(updated + positions)


def fixture(name='common'):
    if name == 'stepped':
        model = SteppedFamilies().eval().requires_grad_(False)
        x = torch.arange(512).remainder(17).sub(8).float().div(8).reshape(1, 16, 32)
        rhs = torch.arange(512).remainder(13).sub(6).float().div(16).reshape(1, 16, 32)
        return model, (x, rhs)
    model = CommonFamilies().eval().requires_grad_(False)
    x = torch.arange(64).remainder(17).sub(8).float().div(8).reshape(8, 8)
    return model, (x,)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_identity(snapshot):
    import fxbx
    import fxbex
    import tclmachine
    import tplmachine
    expected = {'fxbx': snapshot/'consumer/fxbx', 'fxbex': snapshot/'consumer/fxbex',
                'tclmachine': snapshot/'producer/tclmachine', 'tplmachine': snapshot/'producer/tplmachine'}
    actual = {module.__name__: Path(module.__file__).resolve().parent
              for module in (fxbx, fxbex, tclmachine, tplmachine)}
    assert actual == expected, (actual, expected)
    manifest = json.loads((snapshot/'source-manifest.json').read_text())
    for relative, digest in manifest['files'].items():
        assert sha(snapshot/relative) == digest, relative
    return {'module_paths': {key: str(path) for key, path in actual.items()},
            'source_manifest_sha256': sha(snapshot/'source-manifest.json')}


def build(root, snapshot, fixture_name='common'):
    from tplmachine.fxb_export.model_export import build_model
    root.mkdir(parents=True, exist_ok=False)
    identity = source_identity(snapshot)
    os.environ['TCLMACHINE_ARTIFACT_ROOT'] = str(root/'artifacts')
    model, args = fixture(fixture_name)
    output = root/f'{fixture_name}-families.fxb'
    changes = [tuple(value+.5 for value in args), tuple(-value for value in args)]
    started = time.perf_counter()
    envelope = build_model(model, output, example_inputs=args, concurrency=1,
        source_metadata={'architecture': type(model).__name__, 'scope': 'small synthetic common-family fixture'},
        verification={'validation_inputs': changes, 'atol': 0., 'rtol': 0., 'repeats': 2,
                      'replay_timeout': 36000})
    assert envelope['status'] == 'verified', envelope
    replay = envelope['result']['replay']
    assert replay['producer_imports'] == [] and replay['compile_attempts'] == []
    assert all(call['cpu_routes'] == 0 for call in replay['calls'])
    write(root/'build-envelope.json', envelope)
    write(root/'build-summary.json', {'status': 'verified', 'output': str(output),
        'fxb_sha256': sha(output), 'wall_s': time.perf_counter()-started,
        'independent_replay_calls': len(replay['calls']), 'producer_imports': [], 'compile_attempts': [],
        'compiler_timeout': 'none', 'source_identity': identity})
    assert source_identity(snapshot) == identity
    print(json.dumps(json.loads((root/'build-summary.json').read_text())), flush=True)


def readback(root, snapshot, fixture_name='common'):
    import furiosa.torch.compiler as compiler
    import furiosa.torch.config as config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB, SafeTensorWeights
    from fxbex.execution_fxb import read_execution_plan
    from fxbex.native_fxb import validate_native
    identity = source_identity(snapshot)
    output = root/f'{fixture_name}-families.fxb'
    gates = {}
    for command in ('show', 'inspect'):
        with (root/f'fxb-{command}.txt').open('w') as stream:
            result = subprocess.run(['fxb', command, str(output)], stdout=stream, stderr=subprocess.STDOUT)
        gates[command] = {'returncode': result.returncode, 'path': str(root/f'fxb-{command}.txt'),
                          'sha256': sha(root/f'fxb-{command}.txt')}
        assert result.returncode == 0, gates[command]
    native = validate_native(output, verify_official=True)
    plan = read_execution_plan(output)
    assert native['format_version'] == 2 and native['weightless']
    assert all(value['dtype'] == 'float32' for value in plan['tensors'].values())
    write(root/'native-readback.json', native)
    write(root/'execution-plan-readback.json', plan)
    report = json.loads((root/'build-envelope.json').read_text())
    producer_plan = json.loads(Path(report['result']['build']['plan']).read_text())
    receipts = []
    for key, kernel in plan['kernels'].items():
        produced = producer_plan['kernels'][key]
        assert produced['edf_sha256'] == kernel['edf_sha256']
        path = Path(produced['edf_path']).parent/'contract.json'
        contract = json.loads(path.read_text())
        receipts.append({'kernel': key, 'source_identity': contract['source_identity'],
                         'source_sha256': hashlib.sha256(contract['graph_metadata'].encode()).hexdigest(),
                         'edf_sha256': kernel['edf_sha256'], 'contract_path': str(path),
                         'execution_kind': kernel.get('execution_kind', 'npu_compute')})
    kinds = {receipt['source_identity']['kind'] for receipt in receipts}
    if fixture_name == 'stepped':
        assert {'closed-static-layout', 'public-functional-update-family',
                'public-prepared-constant'} <= kinds, kinds
        updates = {receipt['source_identity'].get('operation') for receipt in receipts
                   if receipt['source_identity']['kind'] == 'public-functional-update-family'}
        assert {'copy', 'slice_scatter'} <= updates, updates
        assert any(receipt['execution_kind'] == 'static_value_preparation' and
                   receipt['source_identity']['kind'] == 'public-prepared-constant' for receipt in receipts)
    else:
        assert {'closed-static-layout', 'public-fp32-vector-contraction',
                'public-constant-padding-family', 'public-structured-matrix'} <= kinds, kinds
        assert any(receipt['source_identity'].get('strategy') == 'fused' for receipt in receipts)
    inventory_path = Path(report['result']['build']['plan']).with_name('operator-inventory.json')
    inventory = json.loads(inventory_path.read_text())
    alias_rows = [row for row in inventory['nodes'] if row['operator'] == 'aten.alias.default']
    aliases = [row['node'] for row in alias_rows]
    assert all(row['admission'] == 'metadata_admitted' for row in alias_rows)
    assert not any(name in plan['tensors'] for name in aliases)
    assert not set(aliases) & set(plan['entries']['forward']['outputs'])
    model, args = fixture(fixture_name)
    roll_dim = -1 if fixture_name == 'stepped' else 0
    variants = [args, tuple(value+.5 for value in args), tuple(-value for value in args),
                tuple(value.roll(1, dims=roll_dim) for value in args)]
    with torch.no_grad():references = [model(*values) for values in variants]
    config.set_cpu_fallback(False)
    rows = []
    def forbidden(*args, **kwargs):raise AssertionError('Compilation/subprocess forbidden during readback')
    for reload_index in range(2):
        trace = root/f'readback-trace-{reload_index}.json'
        with patch.object(compiler, 'compile', forbidden), patch.object(torch, 'compile', forbidden), patch.object(subprocess, 'Popen', forbidden):
            with GraphFXB(output, weights=SafeTensorWeights(str(output)+'.verified/weights')) as runtime:
                with Profiler(str(trace)):
                    actual = [runtime.predict(values)[0] for values in variants]
        mismatches = []
        for result, reference in zip(actual, references):
            assert result.dtype == reference.dtype and result.shape == reference.shape
            mismatches.append(int((result.view(torch.int32) != reference.view(torch.int32)).sum()))
        events = json.loads(trace.read_text())['traceEvents']
        tasks = {event['name'].split('::Task::', 1)[1] for event in events
                 if '::Task::execution_plan::' in event.get('name', '')}
        expected = {f"execution_plan::forward::{i}::{step['kernel']}" for i, step in enumerate(plan['entries']['forward']['steps'])
                    if plan['kernels'][step['kernel']].get('execution_kind', 'npu_compute') == 'npu_compute'}
        cpu_routes = sum(event.get('name') == 'run_by_cpu' for event in events)
        assert expected <= tasks and expected and cpu_routes == 0
        assert mismatches == [0]*len(variants) and config.get_cpu_fallback() is False
        rows.append({'reload': reload_index, 'calls': len(variants), 'changed_inputs': 3,
                     'bit_mismatches': mismatches, 'npu_confirmed_compute_steps': len(expected),
                     'npu_task_events': sum('::Task::execution_plan::' in event.get('name', '') for event in events),
                     'cpu_routes': cpu_routes, 'cpu_fallback_enabled': False,
                     'trace_path': str(trace), 'trace_sha256': sha(trace)})
    summary = {'status': 'verified', 'output': str(output), 'fxb_sha256': sha(output),
               'native_format_version': 2, 'official_readers': gates, 'kernel_receipts': receipts,
               'noncomputational_aliases': aliases, 'independent_replay_calls': len(report['result']['replay']['calls']),
               'fresh_readbacks': rows, 'source_identity': identity,
               'full_hf_model_and_full_validation': 'not_run; small common-family fixture only'}
    write(root/'summary.json', summary)
    assert source_identity(snapshot) == identity
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--phase', choices=('build', 'readback'), required=True)
    parser.add_argument('--fixture', choices=('common', 'stepped'), default='common')
    args = parser.parse_args()
    torch.set_num_threads(2)
    (build if args.phase == 'build' else readback)(args.out.absolute(), args.snapshot.absolute(), args.fixture)
