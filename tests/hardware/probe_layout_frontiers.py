"""Precompile closed fanout layout graphs, then reload with strict NPU traces."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

os.environ['FXBX_TRACE_STEPS'] = '1'
os.environ.setdefault('RAYON_NUM_THREADS', '4')


class QKV(torch.nn.Module):
    def forward(self, x):
        y = x.transpose(1, 2)
        return tuple(torch.ops.aten.slice.Tensor(y, 2, i*2048, (i+1)*2048)
                     .view(1, 16, 16, 128).transpose(1, 2).float().contiguous() for i in range(3))


class Rotary(torch.nn.Module):
    def forward(self, x, c, s):
        y = x.transpose(1, 2)
        a = torch.ops.aten.slice.Tensor(y, 3, 0, 32)
        b = torch.ops.aten.slice.Tensor(y, 3, 32, 64)
        return (y*c + torch.cat((-b, a), -1)*s).contiguous()


class Split(torch.nn.Module):
    def forward(self, x):
        a, b, c = x.transpose(1, 2).split(1024, dim=1)
        return ((a*b+c).transpose(1, 2)*1.5).contiguous()


CASES = {'qkv': (QKV, ((1, 6144, 16),)),
         'rotary': (Rotary, ((1, 16, 8, 64), (1, 1, 16, 64), (1, 1, 16, 64))),
         'split': (Split, ((1, 16, 3072),))}


def fixture(name):
    model, shapes = CASES[name]
    values = tuple(torch.arange(torch.tensor(shape).prod().item()).remainder(31).sub(15)
                   .to(torch.bfloat16).div(8).reshape(shape) for shape in shapes)
    return model(), values


def prepare(root, name):
    from tplmachine.graph_capture import capture_for_export
    from tplmachine.execution_plan import export_model
    directory = root / name
    directory.mkdir(parents=True, exist_ok=False)
    model, values = fixture(name)
    exported = capture_for_export(model, values)
    boundaries = [n for n in exported.graph.nodes if n.meta.get('tclmachine_layout_boundary')]
    assert len(boundaries) == {'qkv': 4, 'rotary': 3, 'split': 2}[name]
    assert any(len(n.users) == 3 for n in boundaries)
    started = time.perf_counter()
    built = export_model(exported, values, directory / 'model.fxb', compile_workers=1,
                         artifact_root=directory / 'artifacts', source_metadata={'architecture': type(model).__name__})
    row = {'case': name, 'plan': built['plan'], 'compile_and_package_s': time.perf_counter()-started,
           'input_shapes': [list(v.shape) for v in values], 'dtype': 'bfloat16',
           'boundaries': [{'source': n.args[0].name, 'users': len(n.users)} for n in boundaries]}
    (directory / 'prepared.json').write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)


def run(root, name):
    import furiosa.torch as sdk
    import furiosa.torch.config as config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.evidence import execution_plan_coverage
    config.set_cpu_fallback(False)
    assert config.get_cpu_fallback() is False
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    directory = root / name
    row = json.loads((directory / 'prepared.json').read_text())
    model, values = fixture(name)
    variants = [values, tuple(v+.0625 for v in values), tuple(-v for v in values),
                tuple(v.roll(1, dims=-1) for v in values)]
    references = []
    for args in variants:
        output = model(*args)
        references.append((output,) if isinstance(output, torch.Tensor) else tuple(output))
    times = []
    with GraphFXB(directory / 'model.fxb') as runtime:
        with Profiler(str(directory / 'trace.json')):
            actuals = []
            for args in variants:
                started = time.perf_counter()
                actuals.append(runtime.predict(args))
                times.append(time.perf_counter()-started)
    mismatches = []
    for actual, expected in zip(actuals, references):
        assert len(actual) == len(expected)
        wrong = 0
        for a, b in zip(actual, expected):
            assert a.dtype == b.dtype and a.shape == b.shape
            bits = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
            wrong += int((a.view(bits) != b.view(bits)).sum())
        mismatches.append(wrong)
    events = json.loads((directory / 'trace.json').read_text())['traceEvents']
    coverage = execution_plan_coverage(json.loads(Path(row['plan']).read_text()), events)
    cpu_routes = sum(event.get('name') == 'run_by_cpu' for event in events)
    tasks = sum('::Task::execution_plan::' in event.get('name', '') for event in events)
    passed = (not any(mismatches) and coverage['expected_compute_graphs'] > 1
              and coverage['unknown_graphs'] == 0 and tasks > 0 and cpu_routes == 0
              and config.get_cpu_fallback() is False)
    row.update(status='passed' if passed else 'failed', phase='precompiled_reload',
               bit_mismatches=mismatches, changed_input_calls=3, total_calls=4,
               npu_task_events=tasks, cpu_routes=cpu_routes, cpu_fallback_enabled=config.get_cpu_fallback(),
               coverage=coverage, profiled_call_s=times,
               diagnostic_host_work='input preparation, CPU oracle before trace, final output comparison')
    (directory / 'summary.json').write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)
    assert passed, row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=('prepare', 'run'))
    parser.add_argument('--case', required=True, choices=tuple(CASES))
    args = parser.parse_args()
    torch.set_num_threads(2)
    (prepare if args.phase == 'prepare' else run)(args.out, args.case)
