"""One unregistered FP32 prefix-sum feasibility candidate, never a fallback.

Compile with --out DIR. Only --run executes the retained EDF, after reserving an
NPU slot. Every prefix must match torch.cumsum exactly, including cancellation
and future NaN/Inf isolation; a failed precision gate must remain unresolved.
"""
import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import traceback

SHAPE = (1, 16, 1, 64)


def build_source():
    from tplmachine.structured_matrix import condition_template
    sizes, lines = condition_template('tril', 64, 64)
    sizes.update(B=1, H=16, T=1)
    parameters = ['    x: [B, H, T, C]/f32']
    parameters += [f'    {a}: Axis' for a in sizes if a not in ('B', 'H', 'T', 'C')]
    source = 'def prefix_candidate<' + ', '.join(f'{a}={n}' for a, n in sizes.items()) + '>(\n'
    source += ',\n'.join(parameters) + '\n) -> [B, H, T, C]/f32:\n'
    source += ''.join(f'    assert {a} == {n}\n' for a, n in sizes.items())
    source += '\n'.join(lines) + '''
    broadcast: [B, H, T, R, C]/f32 = tk.TensorOperation(
        %0 = read(x, broadcast_to=[B, H, T, R, C])
        write.to([B, H, T, R, C]/f32)
    )
    selected: [B, H, T, R, C]/f32 = tk.Elementwise(
        %0 = read(broadcast)
        %1 = read(condition)
        %2 = ve.exec(if %1 != i0 { %0 } else { f0.0 })
        write.to([B, H, T, R, C]/f32)
    )
    total: [B, H, T, R]/f32 = tk.ReduceByVe(
        %0 = read(selected)
        %1 = ve.exec(+ t[C] %0)
        write.to([B, H, T, R]/f32)
    )
    y: [B, H, T, C]/f32 = reshape(total)
    return y
'''
    return source


def oracle_cases():
    import torch
    torch.manual_seed(2718)
    cancellation = torch.zeros(SHAPE, dtype=torch.float32)
    cancellation[..., :3] = torch.tensor([1e8, 1., -1e8], dtype=torch.float32)
    assert torch.cumsum(cancellation, 3)[0, 0, 0, -1].item() == 1.
    yield 'cancellation', cancellation
    yield 'positive_random', torch.rand(SHAPE, dtype=torch.float32)
    yield 'negative_random', -torch.rand(SHAPE, dtype=torch.float32)
    yield 'signed_random', torch.randn(SHAPE, dtype=torch.float32)
    for name, offsets in (('future_nan', ((32, float('nan')),)),
                          ('future_inf', ((48, float('inf')),)),
                          ('opposite_infinities', ((40, float('inf')), (56, -float('inf'))))):
        value = torch.ones(SHAPE, dtype=torch.float32)
        for index, scalar in offsets:value[..., index] = scalar
        expected = torch.cumsum(value, 3)
        assert torch.isfinite(expected[..., :offsets[0][0]]).all()
        yield name, value


def package(record, root):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    tensors = {v['name']: {k: v[k] for k in ('shape', 'stride', 'dtype')} | {'kind': kind}
               for kind, values in (('user_input', record['inputs']), ('intermediate', record['outputs']))
               for v in values}
    plan = {'schema': 'tclmachine.execution-plan.v1',
            'source_metadata': {'architecture': 'ResearchPrefixSumCandidate'},
            'source_identity': record['source_identity'], 'compatibility': record['compatibility'],
            'compiler_identity': record['compiler_identity'],
            'device_config': {'fusion': 8, 'mesh': 'single'}, 'tensors': tensors,
            'kernels': {'prefix': {k: record[k] for k in
                         ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}},
            'entries': {'forward': {'inputs': ['x'], 'outputs': ['y'], 'state_updates': {},
                        'steps': [{'kernel': 'prefix', 'inputs': ['x'], 'outputs': ['y']}]}}}
    export_execution_plan(plan, root / 'model.fxb')
    return plan


def compile_candidate(root):
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.tcl_layout import _strides
    import torch
    root.mkdir(parents=True, exist_ok=False)
    # CPU oracles use generated tensors, never checkpoint/runtime model values.
    cases = list(oracle_cases())
    source = build_source()
    (root / 'source.tc').write_text(source)
    tensor = {'shape': list(SHAPE), 'stride': list(_strides(SHAPE)), 'dtype': 'float32'}
    base = {'inputs': [tensor | {'name': 'x', 'kind': 'user_input', 'user_index': 0}],
            'outputs': [tensor | {'name': 'y'}],
            'source_identity': {'kind': 'research-only-prefix-sum', 'operation': 'triangular-select-reduce',
                                'shape': list(SHAPE), 'dim': 3}}
    record = compile_source(source, base, artifact_root=root / 'artifacts').contract
    (root / 'record.json').write_text(json.dumps(record, indent=2))
    return {'status': 'compiled_not_executed', 'default_registration': False, 'shape': SHAPE,
            'dtype': 'float32', 'cpu_oracle': 'torch.cumsum(dim=3); no accumulation precision assumption',
            'cancellation_expected_last': float(torch.cumsum(cases[0][1], 3)[0, 0, 0, -1]),
            'oracle_cases': [name for name, _ in cases], 'source_sha256': sha256(source.encode()).hexdigest(),
            'public_sdk_interfaces': ['TCL tk.Elementwise/ve.exec(if)', 'TCL tk.ReduceByVe/+ t[C]',
                                      'furiosa.torch.ir.Runnable.from_serialized_edf'],
            'npu_execution': 'not_run'}


def run_candidate(root):
    import torch
    from fxbx import GraphFXB
    from furiosa.torch.config import set_cpu_fallback
    from furiosa.torch.profiler import Profiler
    set_cpu_fallback(False)
    record = json.loads((root / 'record.json').read_text())
    if record['graph_metadata'] != build_source():raise ValueError('retained EDF source differs from this prototype')
    package(record, root)
    rows = []
    with GraphFXB(root / 'model.fxb') as runtime:
        for index, (name, value) in enumerate(oracle_cases()):
            expected = torch.cumsum(value, 3)
            if index == 0:
                with Profiler(str(root / 'trace.json')):actual, = runtime.predict((value,))
            else:actual, = runtime.predict((value,))
            if actual.dtype != torch.float32 or tuple(actual.shape) != SHAPE:
                raise ValueError('candidate output shape/dtype contract differs')
            same = (actual.view(torch.int32) == expected.view(torch.int32)) | (torch.isnan(actual) & torch.isnan(expected))
            mismatches = int((~same).sum())
            finite = torch.isfinite(actual) & torch.isfinite(expected)
            actual_last, expected_last = float(actual[0, 0, 0, -1]), float(expected[0, 0, 0, -1])
            rows.append({'case': name, 'status': 'exact' if mismatches == 0 else 'precision_contract_unresolved',
                         'mismatched_prefixes': mismatches,
                         'max_finite_abs_error': float((actual[finite]-expected[finite]).abs().max()) if finite.any() else None,
                         'first_channel_last_actual': actual_last if isfinite(actual_last) else str(actual_last),
                         'first_channel_last_expected': expected_last if isfinite(expected_last) else str(expected_last)})
            torch.save({'input': value, 'expected': expected, 'actual': actual}, root / (name+'.pt'))
    events = json.loads((root / 'trace.json').read_text())['traceEvents']
    calls = {e['name'] for e in events if e.get('name', '').startswith('execution_plan::')}
    tasks = {e['name'].split('::Task::', 1)[1] for e in events if '::Task::execution_plan::' in e.get('name', '')}
    cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
    traced = bool(calls) and calls == tasks and cpu == 0
    exact = all(row['status'] == 'exact' for row in rows)
    return {'status': 'exact_candidate_only' if exact and traced else 'precision_contract_unresolved' if not exact else 'execution_evidence_unresolved',
            'default_registration': False, 'numerical_gate': 'exact finite bits; NaNs compared by class; no tolerance relaxation',
            'cpu_routes': cpu, 'npu_trace_confirmed': traced, 'observed_npu_steps': len(tasks),
            'cases': rows, 'limit': 'one fixed-shape candidate; not a registered cumsum implementation'}


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run', action='store_true', help='execute retained EDF only with a reserved NPU slot')
    args = parser.parse_args()
    os.environ['FXBX_TRACE_STEPS'] = '1'
    os.environ.setdefault('RAYON_NUM_THREADS', '5')
    torch.set_num_threads(2)
    phase = 'run' if args.run else 'compile'
    if (args.out / (phase+'-summary.json')).exists():raise FileExistsError('retain each attempt separately')
    try:summary = run_candidate(args.out) if args.run else compile_candidate(args.out)
    except Exception as exc:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / (phase+'-failure.txt')).write_text(traceback.format_exc())
        summary = {'status': phase+'_failed', 'error_type': type(exc).__name__, 'error': str(exc)[-1800:],
                   'default_registration': False}
    (args.out / (phase+'-summary.json')).write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
