"""Precompile bounded positive-step scatter, then compare raw floating bits on NPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

os.environ['FXBX_TRACE_STEPS'] = '1'
os.environ.setdefault('RAYON_NUM_THREADS', '2')
CASES = {'start0': (0, 32, 3), 'start1': (1, 33, 3),
         'start2': (2, 30, 3), 'negative_clamp': (-31, 100, 3)}


def spec(shape, dtype):
    from tplmachine.tcl_layout import _strides
    return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': dtype}


def prepare(root, name, dtype):
    from tplmachine.functional_updates import compile_functional_update
    from tplmachine.static_slices import normalize_slice
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    directory = root/(name+'_'+dtype)
    directory.mkdir(parents=True, exist_ok=False)
    start, end, step = CASES[name]
    geometry = normalize_slice(32, start, end, step)
    specs = [spec((1, 16, 32), dtype), spec((1, 16, geometry.count), dtype)]
    attrs = {'dim': 2, 'start': start, 'end': end, 'step': step}
    started = time.perf_counter()
    record = compile_functional_update(specs, {'operation': 'slice_scatter', 'attributes': attrs},
                                       artifact_root=root/'artifacts')
    kernel = {key: record[key] for key in ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}
    plan = {'schema': 'tclmachine.execution-plan.v1',
            'source_metadata': {'architecture': 'PositiveStepScatter'},
            'source_identity': record['source_identity'], 'compatibility': record['compatibility'],
            'compiler_identity': record['compiler_identity'], 'device_config': {'fusion': 8, 'mesh': 'single'},
            'tensors': {'p0': dict(specs[0], kind='user_input'), 'p1': dict(specs[1], kind='user_input'),
                        'y': dict(specs[0], kind='intermediate')}, 'kernels': {'scatter': kernel},
            'entries': {'forward': {'inputs': ['p0', 'p1'], 'outputs': ['y'], 'state_updates': {},
                                    'steps': [{'kernel': 'scatter', 'inputs': ['p0', 'p1'], 'outputs': ['y']}]}}}
    export_execution_plan(plan, directory/'model.fxb')
    (directory/'plan.json').write_text(json.dumps(plan, indent=2))
    row = {'case': name, 'dtype': dtype, 'attributes': attrs,
           'input_shapes': [s['shape'] for s in specs], 'compile_and_package_s': time.perf_counter()-started,
           'source_cache_reused': record['source_cache_reused'], 'edf_sha256': record['edf_sha256'],
           'source_sha256': hashlib.sha256(record['graph_metadata'].encode()).hexdigest()}
    (directory/'prepared.json').write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)


def values(shape, dtype, shift=0):
    words = ([1, 0x80000001, 0x80000000, 0, 0x7FC12345, 0xFFC54321, 0x7F800000, 0xFF800000, 0x3F800000, 0xBF800000]
             if dtype == 'float32' else [1, 0x8001, 0x8000, 0, 0x7FC1, 0xFFC5, 0x7F80, 0xFF80, 0x3F80, 0xBF80])
    bits = torch.int32 if dtype == 'float32' else torch.int16
    pattern = torch.tensor(words, dtype=torch.int64).to(bits).roll(shift)
    count = 1
    for n in shape:count *= n
    return pattern.repeat((count+len(words)-1)//len(words))[:count].reshape(shape).view(getattr(torch, dtype)).clone()


def run(root, name, dtype):
    import furiosa.torch as sdk
    import furiosa.torch.config as config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.evidence import execution_plan_coverage
    directory = root/(name+'_'+dtype)
    row = json.loads((directory/'prepared.json').read_text())
    base, source = [values(shape, dtype, i*3) for i, shape in enumerate(row['input_shapes'])]
    bits = torch.int32 if dtype == 'float32' else torch.int16
    variants = [(base, source), (base.roll(1, -1), source.roll(1, -1)),
                (base.view(bits).bitwise_not().view(base.dtype), source.view(bits).bitwise_not().view(source.dtype)),
                (base.roll(3, -1), source.roll(2, -1))]
    references = [torch.slice_scatter(x, s, **row['attributes']) for x, s in variants]
    config.set_cpu_fallback(False)
    assert config.get_cpu_fallback() is False
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    with GraphFXB(directory/'model.fxb') as runtime, Profiler(str(directory/'trace.json')):
        actuals = [runtime.predict(args)[0] for args in variants]
    mismatches = [int((actual.view(bits) != expected.view(bits)).sum()) for actual, expected in zip(actuals, references)]
    events = json.loads((directory/'trace.json').read_text())['traceEvents']
    coverage = execution_plan_coverage(json.loads((directory/'plan.json').read_text()), events)
    tasks = sum('::Task::execution_plan::' in event.get('name', '') for event in events)
    cpu = sum(event.get('name') == 'run_by_cpu' for event in events)
    passed = (not any(mismatches) and coverage['npu_confirmed_graphs'] == 1 and coverage['unknown_graphs'] == 0
              and tasks > 0 and cpu == 0 and config.get_cpu_fallback() is False)
    row.update(status='passed' if passed else 'failed', phase='precompiled_reload', bit_mismatches=mismatches,
               total_calls=4, changed_input_calls=3, npu_task_events=tasks, cpu_routes=cpu,
               cpu_fallback_enabled=config.get_cpu_fallback(), coverage=coverage,
               bit_patterns='positive/negative subnormals, signed zeros, signed NaN payloads, infinities, finite values')
    (directory/'summary.json').write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)
    assert passed, row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=('prepare', 'run'))
    parser.add_argument('--case', required=True, choices=tuple(CASES))
    parser.add_argument('--dtype', choices=('float32', 'bfloat16'), default='float32')
    args = parser.parse_args()
    torch.set_num_threads(2)
    (prepare if args.phase == 'prepare' else run)(args.out, args.case, args.dtype)
