"""Test public TCL spellings against a discriminating FP32 FMA oracle.

This is research, not a registered lowering. Parser/compile failures are retained
and never interpreted as CPU fallback. Run only with the coordinator's NPU slot.
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

os.environ['FXBX_TRACE_STEPS'] = '1'


def main():
    import torch
    from furiosa.torch.config import set_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.edf_export import _tensor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    set_cpu_fallback(False)
    # The first value MUST distinguish one rounding from two roundings.
    a = torch.tensor([1 + 2**-23, 1., -1., 0., 2., -2., 3., -3.] * 4)
    b = torch.tensor([1 - 2**-23, 2., 3., 4., 5., 6., 7., 8.] * 4)
    c = torch.tensor([-1., 3., 4., 5., 6., 7., 8., 9.] * 4)
    reference = torch.addcmul(c, a, b)
    assert reference[0] == -(2**-46) and (a * b + c)[0] == 0
    values = (a, b, c)
    specs = [_tensor(x, f'p{i}') for i, x in enumerate(values)]
    output = _tensor(reference, 'y')
    rows = []
    for name, expression in (
            ('separate_instructions', None),
            ('nested_expression', '%0 * %1 + %2'),
            ('fma_prefix', 'fma %0, %1, %2'),
            ('fma_call', 'fma(%0, %1, %2)'),
            ('fma_f_prefix', 'fma_f %0, %1, %2')):
        root = args.out / name
        root.mkdir()
        row = {'case': name, 'status': 'failed', 'expression': expression}
        start = time.perf_counter()
        try:
            instructions = (f'        %3 = ve.exec({expression})' if expression else
                            '        %3 = ve.exec(%0 * %1)\n        %4 = ve.exec(%3 + %2)')
            source = f'''def probe<N=32>(p0: [N]/f32, p1: [N]/f32, p2: [N]/f32) -> [N]/f32:
    assert N == 32
    y: [N]/f32 = tk.Elementwise(
        %0 = read(p0)
        %1 = read(p1)
        %2 = read(p2)
{instructions}
        write.to([N]/f32)
    )
    return y
'''
            record = compile_source(source, {'inputs': specs, 'outputs': [output],
                'source_identity': {'kind': 'research-fma-spelling', 'spelling': name}},
                artifact_root=root / 'artifacts').contract
            row['compile_s'] = time.perf_counter() - start
            tensors = {s['name']: {k: s[k] for k in ('shape', 'stride', 'dtype')} |
                       {'kind': 'user_input'} for s in specs}
            tensors['y'] = {k: output[k] for k in ('shape', 'stride', 'dtype')} | {'kind': 'intermediate'}
            plan = {'schema': 'tclmachine.execution-plan.v1',
                    'source_metadata': {'architecture': 'PublicFmaProbe'},
                    'source_identity': record['source_identity'],
                    'compatibility': record['compatibility'],
                    'compiler_identity': record['compiler_identity'],
                    'device_config': {'fusion': 8, 'mesh': 'single'}, 'tensors': tensors,
                    'kernels': {'fma': {k: record[k] for k in
                        ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}},
                    'entries': {'forward': {'inputs': [s['name'] for s in specs],
                        'outputs': ['y'], 'state_updates': {}, 'steps': [
                            {'kernel': 'fma', 'inputs': [s['name'] for s in specs], 'outputs': ['y']}]}}}
            export_execution_plan(plan, root / 'model.fxb')
            with GraphFXB(root / 'model.fxb') as runtime, Profiler(str(root / 'trace.json')):
                actual, = runtime.predict(values)
            events = json.loads((root / 'trace.json').read_text())['traceEvents']
            tasks = [e for e in events if '::Task::execution_plan::' in e.get('name', '')]
            cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
            assert tasks and not cpu, 'missing NPU task or observed CPU route'
            differences = int((actual.view(torch.int32) != reference.view(torch.int32)).sum())
            row.update(status='exact_fma' if differences == 0 else 'not_fma',
                       bitwise_differences=differences, first_actual=float(actual[0]),
                       first_expected=float(reference[0]), npu_tasks=len(tasks), cpu_routes=cpu)
        except Exception as exc:
            row.update(error_type=type(exc).__name__, error=str(exc)[-1600:])
            (root / 'failure.txt').write_text(traceback.format_exc())
        row['wall_s'] = time.perf_counter() - start
        rows.append(row)
        (args.out / 'summary.json').write_text(json.dumps(rows, indent=2))
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
