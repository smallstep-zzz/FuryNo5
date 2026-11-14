"""Compile then reload closed strided-view layout regions with strict NPU traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

os.environ['FXBX_TRACE_STEPS'] = '1'
os.environ.setdefault('RAYON_NUM_THREADS', '5')


class SplitView(torch.nn.Module):
    def forward(self, x):
        split = torch.ops.aten.slice.Tensor(x.transpose(1, 2), 2, 0, 2048)
        return split.view(1, 16, 16, 128).transpose(1, 2).contiguous()


class IdentityView(torch.nn.Module):
    def forward(self, x):
        split = torch.ops.aten.slice.Tensor(x, 3, 0, 256)
        return split.view(1, 16, 8, 256).contiguous()


CASES = {'split_view': (SplitView, (1, 6144, 16)),
         'identity_view': (IdentityView, (1, 16, 8, 512))}


def prepare(root):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tplmachine.graph_layout import collect_layout
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.tcl_layout import build_layout
    root.mkdir(parents=True, exist_ok=False)
    for name, (model_type, shape) in CASES.items():
        directory = root / name
        directory.mkdir()
        x = torch.zeros(shape, dtype=torch.bfloat16)
        exported = torch.export.export(model_type(), (x,), strict=False)
        calls = [n for n in exported.graph.nodes if n.op == 'call_function']
        region = collect_layout(calls[0])
        assert region is not None and region['consumed'] == tuple(calls)
        assert any(op['op'] == 'reshape' for op in region['operations'])
        view = next(n for n in calls if n.target is torch.ops.aten.view.default)
        assert not view.args[0].meta['val'].is_contiguous()
        program = build_layout(shape, 'bfloat16', region['operations'])
        (directory / 'source.tc').write_text(program.dsl)
        source = {'kind': 'exported_closed_strided_view_layout',
                  'graph_sha256': hashlib.sha256(str(exported.graph).encode()).hexdigest(),
                  'operations': region['operations']}
        base = {'inputs': [dict(region['input_spec'], name='x', kind='user_input', user_index=0)],
                'outputs': [dict(region['output_spec'], name='y')], 'source_identity': source}
        started = time.perf_counter()
        record = compile_source(program.dsl, base, artifact_root=directory / 'artifacts').contract
        tensors = {'x': {k: base['inputs'][0][k] for k in ('shape', 'stride', 'dtype')} | {'kind': 'user_input'},
                   'y': {k: base['outputs'][0][k] for k in ('shape', 'stride', 'dtype')} | {'kind': 'intermediate'}}
        plan = {'schema': 'tclmachine.execution-plan.v1',
                'source_metadata': {'architecture': model_type.__name__},
                'source_identity': record['source_identity'], 'compatibility': record['compatibility'],
                'compiler_identity': record['compiler_identity'],
                'device_config': {'fusion': 8, 'mesh': 'single'}, 'tensors': tensors,
                'kernels': {'layout': {k: record[k] for k in ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}},
                'entries': {'forward': {'inputs': ['x'], 'outputs': ['y'], 'state_updates': {},
                                        'steps': [{'kernel': 'layout', 'inputs': ['x'], 'outputs': ['y']}]}}}
        export_execution_plan(plan, directory / 'model.fxb')
        (directory / 'plan.json').write_text(json.dumps(plan, indent=2))
        metadata = {'case': name, 'compile_s': time.perf_counter() - started,
                    'input_shape': list(shape), 'output_shape': list(program.output_shape),
                    'operations': region['operations'], 'edf_sha256': record['edf_sha256'],
                    'view_input_stride': list(view.args[0].meta['val'].stride()),
                    'view_output_stride': list(view.meta['val'].stride()),
                    'compatibility': record['compatibility'], 'compiler_identity': record['compiler_identity']}
        (directory / 'prepared.json').write_text(json.dumps(metadata, indent=2))
        print(json.dumps(metadata), flush=True)


def run(root):
    import furiosa.torch as sdk
    import furiosa.torch.config as config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.evidence import execution_plan_coverage
    config.set_cpu_fallback(False)
    assert config.get_cpu_fallback() is False
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    rows = []
    for name, (model_type, shape) in CASES.items():
        directory = root / name
        row = json.loads((directory / 'prepared.json').read_text())
        x = torch.arange(torch.tensor(shape).prod().item()).remainder(257).sub(128).to(torch.bfloat16).reshape(shape)
        special = x.clone()
        special.reshape(-1)[:4] = torch.tensor([-0., float('nan'), float('inf'), -float('inf')], dtype=x.dtype)
        values = (x, x + 1, -x, special)
        references = [model_type()(value) for value in values]
        times = []
        with GraphFXB(directory / 'model.fxb') as runtime:
            with Profiler(str(directory / 'trace.json')):
                actuals = []
                for value in values:
                    started = time.perf_counter()
                    actual, = runtime.predict((value,))
                    times.append(time.perf_counter() - started)
                    actuals.append(actual)
        mismatches = [int((actual.view(torch.int16) != reference.view(torch.int16)).sum())
                      for actual, reference in zip(actuals, references)]
        assert mismatches == [0] * len(values), mismatches
        events = json.loads((directory / 'trace.json').read_text())['traceEvents']
        coverage = execution_plan_coverage(json.loads((directory / 'plan.json').read_text()), events)
        cpu_routes = sum(event.get('name') == 'run_by_cpu' for event in events)
        tasks = sum('::Task::execution_plan::' in event.get('name', '') for event in events)
        assert coverage['npu_confirmed_graphs'] == 1 and coverage['unknown_graphs'] == 0
        assert tasks > 0 and cpu_routes == 0 and config.get_cpu_fallback() is False
        row.update(status='passed', phase='precompiled_reload', dtype='bfloat16',
                   bit_mismatches=mismatches, changed_input_calls=3, total_calls=len(values),
                   npu_task_events=tasks, cpu_routes=cpu_routes, cpu_fallback_enabled=False,
                   coverage=coverage, profiled_call_s=times,
                   diagnostic_host_work='input creation, CPU oracle before trace, final output comparison')
        rows.append(row)
        (root / 'summary.json').write_text(json.dumps(rows, indent=2))
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--phase', required=True, choices=('prepare', 'run'))
    args = parser.parse_args()
    torch.set_num_threads(2)
    (prepare if args.phase == 'prepare' else run)(args.out)
