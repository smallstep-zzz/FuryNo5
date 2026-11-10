"""Three tiny public-gather layout value probes; no PyTorch alias guarantee."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module


def run(root, source_root, package_helper):
    import torch
    import furiosa.torch as sdk
    from furiosa.torch import config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.edf_export import _tensor
    from tplmachine.tcl_compiler import compile_source
    load('tplmachine.static_slices', source_root/'static_slices.py')
    layout = load('tplmachine.positive_step_slice_probe', source_root/'tcl_layout.py')
    helper = load('value_package_helper', package_helper)
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    config.set_cpu_fallback(False); assert config.get_cpu_fallback() is False
    sdk.set_fusion(8); sdk.set_mesh_kind(sdk.MeshKind.Single())
    base = torch.linspace(-1, 1, 512).reshape(1, 16, 32)
    patterns = [-2147483648, 0x7fc12345, 0x7f800000, -8388608, 1, -2147483647,
                0x7fa12345, -4119739, 0, 0x00800000, -2139095040, 0x7f7fffff]
    for row in range(16):base[0, row, :len(patterns)] = torch.tensor(patterns, dtype=torch.int32).view(torch.float32)
    variants = [base, base.roll(1, dims=-1), base.flip(-1)]
    rows = []
    for start in (0, 1, 2):
        case = root/f'start-{start}'; case.mkdir()
        row = {'start': start, 'step': 3, 'status': 'failed', 'input_shape': [1, 16, 32],
               'phase': 'compile_beforeNPU', 'scope': 'dense output values; escaping Torch slice strides and aliases are not admitted'}
        try:
            program = layout.build_layout((1, 16, 32), 'float32', [{'op': 'slice', 'dim': 2, 'start': start, 'step': 3}])
            assert not program.logical_contiguous
            assert 'gather(' in program.dsl and 've.exec' not in program.dsl
            (case/'source.tc').write_text(program.dsl)
            expected = [value[:, :, start::3].contiguous() for value in variants]
            base_contract = {'inputs': [_tensor(base, 'p0') | {'kind': 'user_input', 'user_index': 0}],
                'outputs': [{'name': 'y', 'shape': list(program.output_shape), 'dtype': 'float32',
                             'stride': list(program.output_stride)}],
                'source_identity': {'kind': 'public-positive-step-slice', 'start': start, 'step': 3,
                                    'storage_contract': program.storage_contract}}
            record = compile_source(program.dsl, base_contract, artifact_root=case/'artifacts').contract
            helper.package(record, case/'model.fxb')
            row['phase']='npu_execution'
            with GraphFXB(case/'model.fxb') as runtime:
                for attempt in range(3):
                    trace = case/f'trace-{attempt}.json'
                    with Profiler(str(trace)):
                        actuals = []
                        for value in variants:
                            actual, = runtime.predict((value,))
                            sdk.current_stream(torch.device('furiosa:0')).synchronize()
                            actuals.append(actual)
                    events = json.loads(trace.read_text())['traceEvents'] if trace.exists() else []
                    tasks = [event for event in events if '::Task::execution_plan::' in event.get('name', '')]
                    if tasks:break
            mismatches = []
            for actual, reference in zip(actuals, expected):
                assert actual.shape == reference.shape and actual.dtype == reference.dtype
                mismatches.append(int((actual.view(torch.int32) != reference.view(torch.int32)).sum()))
            cpu = sum('run_by_cpu' in e.get('name', '') or 'cpu_fallback' in e.get('name', '').lower() for e in events)
            steps = {e['name'] for e in events if e.get('name', '').startswith('execution_plan::')}
            confirmed = {e['name'].split('::Task::', 1)[1] for e in tasks}
            row.update(output_shape=list(program.output_shape), bit_mismatches=mismatches, changed_input_calls=2,
                       npu_task_events=len(tasks), cpu_routes=cpu, cpu_fallback_enabled=config.get_cpu_fallback(),
                       trace=str(trace), trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
                       edf_sha256=record['edf_sha256'], source_sha256=hashlib.sha256(program.dsl.encode()).hexdigest(),
                       special_values=['NaN_payload', 'signaling_NaN', 'positive_infinity', 'negative_infinity',
                                       'positive_zero', 'negative_zero', 'positive_subnormal', 'negative_subnormal'])
            if mismatches == [0, 0, 0] and tasks and steps == confirmed and cpu == 0 and config.get_cpu_fallback() is False:
                row['status'] = 'passed'
                row['phase'] = 'complete'
        except Exception as error:
            row.update(error_type=type(error).__name__, error=str(error)[-1600:])
            (case/'failure.txt').write_text(traceback.format_exc())
        rows.append(row); (root/'summary.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(json.dumps(row), flush=True)
    return 0 if all(row['status'] == 'passed' for row in rows) else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--package-helper', type=Path, default=Path('/root/fxbx_tclmachine_test/probe_value_repairs.py'))
    args = parser.parse_args()
    os.environ['FXBX_TRACE_STEPS'] = '1'; os.environ.setdefault('RAYON_NUM_THREADS', '5')
    return run(args.out, args.source_root, args.package_helper)


if __name__ == '__main__':raise SystemExit(main())
