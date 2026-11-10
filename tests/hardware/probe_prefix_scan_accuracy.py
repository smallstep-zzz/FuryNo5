"""Exact CPU oracles and isolated, precompiled native scan NPU probes.

No registration or CPU fallback. ``run`` never compiles. Execute it only under
the coordinator's exclusive NPU lease, in a fresh worker for each strategy.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import traceback

import torch

SHAPE = (1, 16, 1, 64)
PRIMARY_SOURCES = {
    'torch_cumsum': 'https://raw.githubusercontent.com/pytorch/pytorch/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cpu/ReduceOpsKernel.cpp',
    'torch_accumulator': 'https://raw.githubusercontent.com/pytorch/pytorch/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/AccumulateType.h',
    'public_ve': 'https://developer.furiosa.ai/furiosa-opt/book/computing-tensors/vector-engine/intra-slice-chain.html',
}


def spec():
    return {'shape': list(SHAPE), 'stride': [1024, 64, 64, 1], 'dtype': 'float32'}


def exact_mask(actual, expected):
    return (actual.view(torch.int32) == expected.view(torch.int32)) | (torch.isnan(actual) & torch.isnan(expected))


def serial_fp64(value):
    """Diagnostic CPU oracle for the pinned public CPU kernel, never runtime code."""
    acc = torch.zeros(value.shape[:-1], dtype=torch.float64)
    result = torch.empty_like(value)
    for i in range(value.shape[-1]):
        acc = acc + value[..., i].double()
        result[..., i] = acc.float()
    return result


def _round_integer(value, shift):
    if shift <= 0:return value << -shift
    top, tail = value >> shift, value & ((1 << shift)-1)
    half = 1 << (shift-1)
    return top + int(tail > half or (tail == half and top & 1))


def integer_fp64_prefix_words(words):
    """CPU-only software-FP64 feasibility oracle, not a runtime implementation.

    Finite state is a signed integer significand times a power of two. Round
    every addition to 53 significant bits before rounding each output to FP32.
    Python integers deliberately serve only as an independent diagnostic model;
    their availability says nothing about an executable I32-limb NPU lowering.
    """
    mantissa, power, special = 0, 0, None
    outputs = []
    for raw in words:
        raw &= 0xffffffff
        sign, exponent, fraction = raw >> 31, (raw >> 23) & 255, raw & 0x7fffff
        if special == 'nan' or (exponent == 255 and fraction):
            special = 'nan'
        elif exponent == 255:
            incoming = 'negative_inf' if sign else 'positive_inf'
            special = 'nan' if special is not None and special != incoming else incoming
        elif special is None:
            incoming = fraction | (1 << 23) if exponent else fraction
            incoming = -incoming if sign else incoming
            incoming_power = exponent-150 if exponent else -149
            if not mantissa:
                mantissa, power = incoming, incoming_power
            elif incoming:
                common = min(power, incoming_power)
                mantissa = (mantissa << (power-common)) + (incoming << (incoming_power-common))
                power = common
            if mantissa:
                negative, magnitude = mantissa < 0, abs(mantissa)
                shift = max(0, magnitude.bit_length()-53)
                magnitude = _round_integer(magnitude, shift)
                power += shift
                if magnitude.bit_length() > 53:
                    magnitude >>= 1
                    power += 1
                mantissa = -magnitude if negative else magnitude
        if special is not None:
            outputs.append({'nan': 0x7fc00000, 'positive_inf': 0x7f800000,
                            'negative_inf': 0xff800000}[special])
        elif not mantissa:
            outputs.append(0)  # initial +0 plus either signed zero is +0.
        else:
            signbit, magnitude = (1 << 31) if mantissa < 0 else 0, abs(mantissa)
            exponent = magnitude.bit_length()-1+power
            if exponent < -126:
                bits = _round_integer(magnitude, -149-power)
            else:
                rounded = _round_integer(magnitude, magnitude.bit_length()-24)
                if rounded >= 1 << 24:
                    rounded >>= 1
                    exponent += 1
                bits = 0x7f800000 if exponent > 127 else ((exponent+127) << 23) | (rounded & 0x7fffff)
            outputs.append(signbit | bits)
    return outputs


def serial_integer_fp64(value):
    rows = value.view(torch.int32).reshape(-1, value.shape[-1]).tolist()
    words = [integer_fp64_prefix_words(row) for row in rows]
    return torch.tensor(words, dtype=torch.int64).int().view(torch.float32).reshape(value.shape)


def compensated_fp32(value):
    """Diagnostic Neumaier candidate; intentionally never used by an NPU plan."""
    acc, correction = torch.zeros(value.shape[:-1]), torch.zeros(value.shape[:-1])
    result = torch.empty_like(value)
    for i in range(value.shape[-1]):
        x = value[..., i]
        total = acc+x
        correction = correction+torch.where(acc.abs() >= x.abs(), (acc-total)+x, (x-total)+acc)
        acc = total
        result[..., i] = acc+correction
    return result


def adversarial_finite_streams(count=2048):
    """Reach 48..53-bit states from FP32 pieces, then cancel their high parts."""
    generator = torch.Generator().manual_seed(73019)
    exponent = torch.arange(count,dtype=torch.int32)*227//max(1,count-1)-100
    pieces = [torch.ldexp(1.+torch.rand(count,generator=generator),exponent-offset)
              for offset in (0,24,48)]
    a,b,c = pieces
    block = torch.stack((a,b,c,-a,-b,-c,a,-a),dim=1)
    return block.repeat(1,8).contiguous()


def oracle_cases():
    generator = torch.Generator().manual_seed(2718)
    def pattern(values):
        out = torch.zeros(SHAPE, dtype=torch.float32)
        out[..., :len(values)] = torch.tensor(values, dtype=torch.float32)
        return out
    yield 'cancellation', pattern([1e8, 1., -1e8])
    yield 'fp64_tail', pattern([2.**30, 1., -2.**30])
    yield 'fp64_rounding_not_exact_sum', pattern([2.**100, 1., -2.**100])
    yield 'fp64_halfway', pattern([2.**100, 2.**47, -2.**100])
    maximum = torch.finfo(torch.float32).max
    yield 'overflow_recover', pattern([maximum, maximum, -maximum, -maximum, 1.])
    yield 'positive_random', torch.rand(SHAPE, generator=generator)
    yield 'negative_random', -torch.rand(SHAPE, generator=generator)
    yield 'signed_random', torch.randn(SHAPE, generator=generator)
    words = torch.tensor([0, -2147483648, 1, -2147483647, 8388607, -2139095041,
                          8388608, -2139095040], dtype=torch.int32).repeat(128).reshape(SHAPE)
    yield 'zeros_and_subnormals', words.view(torch.float32).clone()
    for name, entries in [('future_nan', [(32, float('nan'))]),
                           ('future_inf', [(48, float('inf'))]),
                           ('opposite_infinities', [(40, float('inf')), (56, -float('inf'))])]:
        out = torch.ones(SHAPE, dtype=torch.float32)
        for offset, scalar in entries:out[..., offset] = scalar
        yield name, out
    # Exponent/cancellation stress is generated from raw synthetic IEEE words.
    raw = torch.randint(-(1 << 31), 1 << 31, SHAPE, generator=generator, dtype=torch.int64).int()
    yield 'ieee_random_words', raw.view(torch.float32).clone()


def cpu_report():
    rows, seen = [], set()
    for name, value in oracle_cases():
        expected = torch.cumsum(value, dim=-1)
        digest = hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
        if digest in seen:raise ValueError('duplicate synthetic oracle')
        seen.add(digest)
        if not bool(exact_mask(serial_fp64(value), expected).all()):
            raise ValueError('installed Torch differs from pinned serial-FP64 hypothesis')
        if not bool(exact_mask(serial_integer_fp64(value), expected).all()):
            raise ValueError('software FP64 CPU model differs from actual Torch')
        acc, sequential = torch.zeros(SHAPE[:-1]), torch.empty_like(value)
        for i in range(64):
            acc = acc + value[..., i]
            sequential[..., i] = acc
        rows.append({'case': name, 'input_sha256': digest,
                     'serial_fp64_mismatches': 0,
                     'software_fp64_cpu_model_mismatches': 0,
                     'serial_fp32_mismatches': int((~exact_mask(sequential, expected)).sum()),
                     'compensated_fp32_mismatches': int((~exact_mask(compensated_fp32(value), expected)).sum())})
    return {'schema': 'prefix-scan-cpu-oracles.v1', 'torch_version': torch.__version__,
            'shape': SHAPE, 'dim': 3, 'dtype': 'float32', 'cases': rows,
            'oracle': 'serial FP64 accumulation, one FP32 cast per prefix',
            'gate': 'finite and signed-zero raw bits exact; NaNs compared by class',
            'primary_sources': PRIMARY_SOURCES, 'npu_execution': 'not_run'}


def run(root, strategy):
    from tplmachine.prefix_scan import build_prefix_scan
    from tests.hardware.probe_prefix_sum_candidate import package
    from fxbx import GraphFXB
    from furiosa.torch.config import set_cpu_fallback, get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.evidence import execution_plan_coverage
    record = json.loads((root/('attempt-'+strategy)/'record.json').read_text())
    program = build_prefix_scan(spec(), {'dim': 3, 'strategy': strategy})
    if record['graph_metadata'].rstrip() != program.dsl:
        raise ValueError('retained scan source differs from frozen factory')
    target = root/('runtime-'+strategy)
    target.mkdir(exist_ok=False)
    plan = package(record, target)
    cases = list(oracle_cases())
    expected = [torch.cumsum(value, dim=3) for _, value in cases]
    set_cpu_fallback(False)
    if get_cpu_fallback() is not False:raise ValueError('CPU fallback must stay disabled')
    rows = []
    for reload in range(2):
        with GraphFXB(target/'model.fxb') as runtime, Profiler(str(target/f'trace-{reload}.json')):
            for (name, value), reference in zip(cases, expected):
                actual, = runtime.predict((value,))
                if actual.dtype != torch.float32 or tuple(actual.shape) != SHAPE:
                    raise ValueError('output contract differs')
                same = exact_mask(actual, reference)
                count = int((~same).sum())
                finite = torch.isfinite(actual) & torch.isfinite(reference)
                def scalar(t):
                    v = float(t[0, 0, 0, -1]);return v if math.isfinite(v) else str(v)
                rows.append({'case': name, 'reload': reload, 'mismatches': count,
                             'max_finite_abs_error': float((actual[finite].double()-reference[finite].double()).abs().max()) if finite.any() else None,
                             'last_actual': scalar(actual), 'last_expected': scalar(reference)})
                torch.save({'input': value, 'expected': reference, 'actual': actual}, target/f'{reload}-{name}.pt')
    events = [e for reload in range(2)
              for e in json.loads((target/f'trace-{reload}.json').read_text())['traceEvents']]
    coverage = execution_plan_coverage(plan, events)
    cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
    tasks = sum('::Task::execution_plan::' in e.get('name', '') for e in events)
    traced = coverage['npu_confirmed_graphs'] == 1 and coverage['unknown_graphs'] == 0 and tasks > 0 and cpu == 0
    return {'schema': 'prefix-scan-npu-accuracy.v1', 'strategy': strategy,
            'status': 'passed_exact' if traced and not any(r['mismatches'] for r in rows) else 'unresolved',
            'cases': rows, 'fresh_loads': 2, 'total_calls': len(rows),
            'default_registration': False, 'cpu_routes': cpu, 'npu_tasks': tasks,
            'coverage': coverage, 'compilation': 'not_run', 'cpu_fallback_enabled': get_cpu_fallback(),
            'source_sha256': hashlib.sha256(record['graph_metadata'].encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--phase', choices=('cpu', 'run'), required=True)
    parser.add_argument('--strategy', choices=('native', 'wide'), default='native')
    args = parser.parse_args()
    os.environ['FXBX_TRACE_STEPS'] = '1'
    torch.set_num_threads(2)
    target = args.out/('cpu-oracles.json' if args.phase == 'cpu' else args.strategy+'-runtime-summary.json')
    if target.exists():raise FileExistsError(target)
    try:report = cpu_report() if args.phase == 'cpu' else run(args.out, args.strategy)
    except Exception as exc:
        args.out.mkdir(parents=True, exist_ok=True)
        report = {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)[-1400:]}
        (args.out/(args.strategy+'-'+args.phase+'-failure.txt')).write_text(traceback.format_exc())
    target.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':main()
