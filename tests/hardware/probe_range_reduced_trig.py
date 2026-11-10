"""Opt-in bounded FP32 Cody-Waite sin/cos probe; never a default rule.

Every input must be finite and |x| <= 10000. A production caller would need a
static/proven-buffer dependency proof, not an assumption about a model family.
All range reduction and trigonometry execute in the public TCL program. CPU
operations below are test-fixture creation, admission checks and an oracle.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time
import traceback

BOUND = 10000.
HIGH = 6.28125
LOW = 0.0019353071795864769
INV_PERIOD = 0.15915494309189535
ATOL = RTOL = 3e-6


def fixtures(size):
    import torch
    if type(size) is not int or not 64 <= size <= 65536:
        raise ValueError('fixture width must be a static integer in 64..65536')
    generator = torch.Generator().manual_seed(20261110)
    periods = torch.tensor([-1591, -1024, -100, -3, -2, -1, 0, 1, 2, 3, 100, 1024, 1591], dtype=torch.float32)
    centers = torch.cat((periods * (2*math.pi), (periods + .5) * (2*math.pi), torch.tensor([-BOUND, BOUND, -0., 0.])))
    neighbors = torch.cat((centers, torch.nextafter(centers, torch.full_like(centers, math.inf)),
                           torch.nextafter(centers, torch.full_like(centers, -math.inf))))
    neighbors = neighbors[neighbors.abs() <= BOUND]
    boundaries = neighbors.repeat((size + len(neighbors)-1)//len(neighbors))[:size]
    values = {'rotary16': torch.linspace(-16, 16, size),
              'wide10000': torch.linspace(-BOUND, BOUND, size),
              'period_and_wrap_boundaries': boundaries,
              'seeded_wide': (torch.rand(size, generator=generator)*2-1)*BOUND}
    for value in values.values():
        if not bool(torch.isfinite(value).all()) or float(value.abs().max()) > BOUND:
            raise ValueError('probe fixture violates finite |x|<=10000 precondition')
    return values


def cpu_reference(value, operation):
    import torch
    return getattr(torch, operation)(value.double()).float()


def cpu_reduced(value):
    """F32 stage oracle; conversion tie choice cannot change periodic meaning."""
    import torch
    scaled = value * INV_PERIOD
    quotient = (scaled.sign() * torch.floor(scaled.abs() + .5)).to(torch.int32).float()
    reduced = (value - quotient * HIGH) - quotient * LOW
    reduced = torch.where(reduced > math.pi, reduced - 2*math.pi, reduced)
    return torch.where(reduced < -math.pi, reduced + 2*math.pi, reduced)


def cpu_check(size):
    import torch
    rows = []
    for domain, value in fixtures(size).items():
        reduced = cpu_reduced(value)
        for operation in ('sin', 'cos'):
            actual = getattr(torch, operation)(reduced)
            expected = cpu_reference(value, operation)
            close = torch.isclose(actual, expected, atol=ATOL, rtol=RTOL)
            rows.append({'domain': domain, 'operation': operation, 'passed': bool(close.all()),
                         'mismatches': int((~close).sum()), 'max_abs': float((actual-expected).abs().max()),
                         'max_reduced_abs': float(reduced.abs().max())})
    return rows


def official_kernels():
    import furiosa.tcl as tcl

    @tcl.tensor_operation
    def quotient(x):
        scaled = tcl.operation.mulf(x, INV_PERIOD)
        integer = tcl.operation.to_int(scaled)
        return tcl.commit.typecast(tcl.operation.to_float(integer), tcl.f32)

    @tcl.tensor_operation
    def subtract_high(q, x):
        product = tcl.operation.mulf(q, HIGH)
        return tcl.commit.typecast(tcl.operation.subf(x, product), tcl.f32)

    @tcl.tensor_operation
    def subtract_low(q, x):
        product = tcl.operation.mulf(q, LOW)
        return tcl.commit.typecast(tcl.operation.subf(x, product), tcl.f32)

    @tcl.tensor_operation
    def wrap_high(x):
        shifted = tcl.operation.subf(x, 2*math.pi)
        return tcl.commit.typecast(tcl.operation.where(x > math.pi, shifted, x), tcl.f32)

    @tcl.tensor_operation
    def wrap_low(x):
        shifted = tcl.operation.addf(x, 2*math.pi)
        return tcl.commit.typecast(tcl.operation.where(x < -math.pi, shifted, x), tcl.f32)

    @tcl.tensor_operation
    def sine(x):
        return tcl.commit.typecast(tcl.operation.sin(x), tcl.f32)

    @tcl.tensor_operation
    def cosine(x):
        return tcl.commit.typecast(tcl.operation.cos(x), tcl.f32)

    @tcl.kernel
    def sin_kernel(x: tcl.Tensor[tcl.f32, [M]]) -> tcl.Tensor[tcl.f32, [M]]:
        q = quotient(x)
        high = subtract_high(q, x)
        low = subtract_low(q, high)
        upper = wrap_high(low)
        reduced = wrap_low(upper)
        return sine(reduced)

    @tcl.kernel
    def cos_kernel(x: tcl.Tensor[tcl.f32, [M]]) -> tcl.Tensor[tcl.f32, [M]]:
        q = quotient(x)
        high = subtract_high(q, x)
        low = subtract_low(q, high)
        upper = wrap_high(low)
        reduced = wrap_low(upper)
        return cosine(reduced)

    return {'sin': sin_kernel, 'cos': cos_kernel}


def prepare(root, size, package_helper):
    import importlib.util
    import torch
    import furiosa.tcl as tcl
    from tplmachine.edf_export import _tensor
    from tplmachine.tcl_compiler import compile_source
    helper_spec = importlib.util.spec_from_file_location('value_package_helper', package_helper)
    helper = importlib.util.module_from_spec(helper_spec); helper_spec.loader.exec_module(helper)
    rows = []
    for operation, kernel in official_kernels().items():
        directory = root/operation; directory.mkdir(parents=True, exist_ok=False)
        row = {'operation': operation, 'status': 'failed'}
        try:
            source = tcl.specialize_kernel(kernel, {'M': size}).dsl
            (directory/'source.tc').write_text(source)
            tensor = torch.zeros(size, dtype=torch.float32)
            base = {'inputs': [_tensor(tensor, 'p0') | {'kind': 'user_input', 'user_index': 0}],
                    'outputs': [_tensor(tensor, 'y')],
                    'source_identity': {'kind': 'bounded-cody-waite-trig-research', 'operation': operation,
                                        'input_domain': {'finite': True, 'max_abs': BOUND},
                                        'required_proof': 'static or proven-buffer dependency; unchecked dynamic values are not qualified',
                                        'default_rule_eligible': False}}
            started = time.monotonic()
            record = compile_source(source, base, artifact_root=directory/'artifacts').contract
            helper.package(record, directory/'model.fxb')
            (directory/'record.json').write_text(json.dumps(record, indent=2))
            row.update(status='prepared', compile_s=time.monotonic()-started,
                       edf_sha256=record['edf_sha256'], source_sha256=hashlib.sha256(source.encode()).hexdigest())
        except Exception as exc:
            row.update(error_type=type(exc).__name__, error=str(exc)[-1800:])
            (directory/'failure.txt').write_text(traceback.format_exc())
        rows.append(row); (root/'prepare.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(json.dumps(row), flush=True)
    return rows


def run(root, size):
    import torch
    import furiosa.torch as sdk
    from furiosa.torch import config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    config.set_cpu_fallback(False); assert config.get_cpu_fallback() is False
    sdk.set_fusion(8); sdk.set_mesh_kind(sdk.MeshKind.Single())
    values = fixtures(size)
    rows = []
    for operation in ('sin', 'cos'):
        directory = root/operation
        row = {'operation': operation, 'status': 'failed', 'input_domain': {'finite': True, 'max_abs': BOUND},
               'default_rule_eligible': False, 'tolerance': {'atol': ATOL, 'rtol': RTOL}}
        if not (directory/'model.fxb').exists():
            row['error'] = 'preparation failed; no package'
            rows.append(row); continue
        try:
            expected = {domain: cpu_reference(value, operation) for domain, value in values.items()}
            with GraphFXB(directory/'model.fxb') as runtime:
                for attempt in range(3):
                    trace = directory/f'trace-{attempt}.json'
                    with Profiler(str(trace)):
                        actuals = {}
                        for domain, value in values.items():
                            actual, = runtime.predict((value,))
                            sdk.current_stream(torch.device('furiosa:0')).synchronize()
                            actuals[domain] = actual
                    events = json.loads(trace.read_text())['traceEvents'] if trace.exists() else []
                    tasks = [event for event in events if '::Task::execution_plan::' in event.get('name', '')]
                    if tasks: break
            comparisons = []
            for domain, actual in actuals.items():
                reference = expected[domain]
                close = torch.isclose(actual, reference, atol=ATOL, rtol=RTOL)
                finite = torch.isfinite(actual)
                differences = (actual[finite].double()-reference[finite].double()).abs()
                comparisons.append({'domain': domain, 'mismatches': int((~close).sum()),
                                    'unexpected_nonfinite': int((~finite).sum()),
                                    'max_abs': float(differences.max()) if differences.numel() else None})
            cpu = sum('run_by_cpu' in e.get('name', '') or 'cpu_fallback' in e.get('name', '').lower() for e in events)
            steps = {e['name'] for e in events if e.get('name', '').startswith('execution_plan::')}
            confirmed = {e['name'].split('::Task::', 1)[1] for e in tasks}
            row.update(comparisons=comparisons, npu_task_events=len(tasks), cpu_routes=cpu,
                       cpu_fallback_enabled=config.get_cpu_fallback(), trace=str(trace),
                       trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), changed_input_calls=len(values)-1)
            if all(c['mismatches']==0 and c['unexpected_nonfinite']==0 for c in comparisons) and tasks and steps==confirmed and cpu==0 and config.get_cpu_fallback() is False:
                row['status'] = 'passed_bounded_candidate'
        except Exception as exc:
            row.update(error_type=type(exc).__name__, error=str(exc)[-1800:])
            (directory/'run-failure.txt').write_text(traceback.format_exc())
        rows.append(row); (root/'summary.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(json.dumps(row), flush=True)
    (root/'summary.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('cpu', 'prepare', 'run'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--size', type=int, default=4096)
    parser.add_argument('--package-helper', type=Path, default=Path('/root/fxbx_tclmachine_test/probe_value_repairs.py'))
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    os.environ['FXBX_TRACE_STEPS'] = '1'; os.environ.setdefault('RAYON_NUM_THREADS', '5')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == 'cpu':
        rows = cpu_check(args.size)
        (args.out/'cpu-check.json').write_text(json.dumps(rows, indent=2, allow_nan=False))
        print(json.dumps(rows), flush=True)
        return 0 if all(row['passed'] for row in rows) else 2
    rows = prepare(args.out, args.size, args.package_helper) if args.phase == 'prepare' else run(args.out, args.size)
    return 0 if all(row['status'] in ('prepared', 'passed_bounded_candidate') for row in rows) else 2


if __name__ == '__main__':
    raise SystemExit(main())
