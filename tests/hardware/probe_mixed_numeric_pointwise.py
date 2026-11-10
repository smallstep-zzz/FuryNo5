"""Sequential precompiled integer/float pointwise probes; no model CPU fallback."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

os.environ['FXBX_TRACE_STEPS'] = '1'
os.environ.setdefault('RAYON_NUM_THREADS', '5')


class Multiply(torch.nn.Module):
    def forward(self, x, mask):return x * mask


class Cast(torch.nn.Module):
    def __init__(self, dtype):super().__init__();self.dtype = dtype
    def forward(self, x):return x.to(self.dtype)


CASES = {f'{operation}_{integer}_{floating}': (operation, integer, floating)
         for operation in ('mask', 'cast') for integer in ('int32', 'int64')
         for floating in ('bfloat16', 'float32')}


def fixture(case):
    operation, integer, floating = CASES[case]
    source, target = getattr(torch, integer), getattr(torch, floating)
    values = [-2**31, 2**31-1, -16777217, 16777217, -259, -257, 0, 1,
              -1, 257, 259, 513, 65537, 2**30+1, 511, -513]
    if integer == 'int64':
        values += [2**31+1, 2**40+1, 2**60+1, 2**63-1, -2**63,
                   2**60+2**36-1, 2**60+2**36+1, 2**60+2**52-1, 2**60+2**52+1]
    if operation == 'mask':
        mask = torch.tensor(values[:16], dtype=source).reshape(1, 16, 1)
        x = torch.full((1, 16, 1024), 1.5, dtype=target)
        return Multiply(), (x, mask)
    values = (values * 3)[:48]
    return Cast(target), (torch.tensor(values, dtype=source).reshape(3, 1, 16),)


def prepare(root, case):
    from tplmachine.execution_plan import export_model
    directory = root / case
    directory.mkdir(parents=True, exist_ok=False)
    model, args = fixture(case)
    started = time.perf_counter()
    built = export_model(model, args, directory / 'model.fxb',
                         artifact_root=directory / 'artifacts', compile_workers=1)
    row = {'case': case, 'compile_and_package_s': time.perf_counter() - started,
           'plan': built['plan'], 'input_shapes': [list(v.shape) for v in args],
           'input_dtypes': [str(v.dtype).removeprefix('torch.') for v in args],
           'output_dtype': str(model(*args).dtype).removeprefix('torch.')}
    (directory / 'prepared.json').write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)


def run(root, case):
    import furiosa.torch as sdk
    import furiosa.torch.config as config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.evidence import execution_plan_coverage
    config.set_cpu_fallback(False)
    assert config.get_cpu_fallback() is False
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    directory = root / case
    row = json.loads((directory / 'prepared.json').read_text())
    model, args = fixture(case)
    variants = [args]
    if len(args) == 2:
        x, mask = args
        variants += [(x + .25, mask.roll(i, dims=1)) for i in (1, 2)]
        variants += [(x, torch.arange(16, dtype=mask.dtype).remainder(2).reshape(mask.shape))]
    else:
        x, = args
        variants += [(x.roll(i, dims=-1),) for i in (1, 2)]
        variants += [(x.bitwise_not(),)]
    references = [model(*values) for values in variants]
    times = []
    with GraphFXB(directory / 'model.fxb') as runtime:
        with Profiler(str(directory / 'trace.json')):
            actuals = []
            for values in variants:
                started = time.perf_counter()
                actual, = runtime.predict(values)
                times.append(time.perf_counter() - started)
                actuals.append(actual)
    bitdtype = torch.int16 if references[0].dtype == torch.bfloat16 else torch.int32
    mismatches = [int((actual.view(bitdtype) != reference.view(bitdtype)).sum())
                  for actual, reference in zip(actuals, references)]
    for actual, reference in zip(actuals, references):
        assert actual.dtype == reference.dtype and actual.shape == reference.shape
    events = json.loads((directory / 'trace.json').read_text())['traceEvents']
    coverage = execution_plan_coverage(json.loads(Path(row['plan']).read_text()), events)
    cpu_routes = sum(event.get('name') == 'run_by_cpu' for event in events)
    tasks = sum('::Task::execution_plan::' in event.get('name', '') for event in events)
    passed = (not any(mismatches) and coverage['npu_confirmed_graphs'] == 1
              and coverage['unknown_graphs'] == 0 and tasks > 0 and cpu_routes == 0
              and config.get_cpu_fallback() is False)
    row.update(status='passed' if passed else 'failed',
               phase='precompiled_reload', bit_mismatches=mismatches, changed_input_calls=3,
               npu_task_events=tasks, cpu_routes=cpu_routes, cpu_fallback_enabled=config.get_cpu_fallback(),
               coverage=coverage, profiled_call_s=times,
               diagnostic_host_work='input creation, CPU oracle before trace, final output comparison')
    (directory / 'summary.json').write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)
    assert mismatches == [0] * len(variants), mismatches
    assert coverage['npu_confirmed_graphs'] == 1 and coverage['unknown_graphs'] == 0
    assert tasks > 0 and cpu_routes == 0 and config.get_cpu_fallback() is False


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=('prepare', 'run'))
    parser.add_argument('--case', required=True, choices=tuple(CASES))
    args = parser.parse_args()
    torch.set_num_threads(2)
    (prepare if args.phase == 'prepare' else run)(args.out, args.case)
