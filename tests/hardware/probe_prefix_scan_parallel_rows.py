"""Replay the same exact FP64 scan across 32 independent rows in one plan."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


ROWS = 32
SHAPE = (1, ROWS, 1, 64)
MIN_AVAILABLE = 6 << 30


def partition_add(max_tactics):
    from tplmachine.fp64_scan_integer import build_integer_prefix_chunk
    from tests.hardware.tcl_stages import partition_tcl, validate_partition

    program = build_integer_prefix_chunk(
        {'shape': [ROWS, 1], 'stride': [1, 1], 'dtype': 'float32'}, {'dim': 1})
    partition = partition_tcl(program.dsl, max_tactics=max_tactics)
    return partition, validate_partition(program.dsl, partition)


def prepare(out, max_tactics, workers, *, prefix_only=False, reclaim_inactive_file=False):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tests.hardware.probe_prefix_scan_full import compile_glue, full_plan
    from tests.hardware.tcl_stage_runtime import build_plan, compile_remaining
    from tests.hardware.tcl_stages import write_stages

    out.mkdir(parents=True, exist_ok=False)
    partition, proof = partition_add(max_tactics)
    stages = out / 'add'
    write_stages(partition, stages)
    (out / 'source-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    memory = {'min_available_bytes': MIN_AVAILABLE, 'reclaim_inactive_file': reclaim_inactive_file}
    compiled = compile_remaining(stages, workers=workers, rayon=2, **memory)
    if compiled['status'] != 'all_stages_compiled':
        raise RuntimeError(f'Stateful add compilation failed. See {stages}/compile-summary.json')
    glue = compile_glue(out, ROWS, **memory)
    plan = full_plan(build_plan(stages), glue, ROWS, diagnostics=not prefix_only)
    export_execution_plan(plan, out / 'model.fxb')
    (out / 'model.plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    entry = plan['entries']['forward']
    return {'status': 'compiled_packaged_not_executed', 'steps': len(entry['steps']),
            'add_steps': len(partition['stages']), 'source_proof': proof, 'shape': list(SHAPE),
            'outputs': entry['outputs']}


def cases(fixture):
    import torch
    from tests.hardware.probe_prefix_scan_accuracy import oracle_cases

    actual = torch.load(fixture, weights_only=True, map_location='cpu')['value']
    if actual.dtype != torch.float32 or tuple(actual.shape) != SHAPE or not actual.is_contiguous():
        raise ValueError('Expected a dense FP32 [1,32,1,64] fixture')
    stress = dict(oracle_cases())
    yield 'actual', actual
    yield 'reordered_rows', actual.flip(1)
    yield 'cancellation_and_overflow', torch.cat((stress['cancellation'], stress['overflow_recover']), 1)
    yield 'special_and_subnormal', torch.cat((stress['opposite_infinities'], stress['zeros_and_subnormals']), 1)


def run(out, fixture):
    import torch
    from fxbx import GraphFXB
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from tplmachine.fp64_scan_integer import evaluate_integer_chunk
    from tplmachine.verified_worker import trace_evidence
    from tests.hardware.probe_prefix_scan_accuracy import exact_mask

    os.environ['FXBX_TRACE_STEPS'] = '1'
    plan = json.loads((out / 'model.plan.json').read_text())
    entry = plan['entries']['forward']
    diagnostic = len(entry['outputs']) == 3
    rows = []
    with GraphFXB(out / 'model.fxb') as runtime:
        for name, value in cases(fixture):
            expected = value.cumsum(3)
            oracle, expected_state = evaluate_integer_chunk(value)
            if not bool(exact_mask(oracle, expected).all()):
                raise ValueError(f'Independent Torch reference differs from software FP64 oracle: {name}')
            trace = out / f'{name}.trace.json'
            start = perf_counter()
            with Profiler(str(trace)):
                prefix, *carry = runtime.predict((value,))
            seconds = perf_counter() - start
            events = json.loads(trace.read_text())['traceEvents']
            evidence = trace_evidence(events, 'forward', entry)
            if tuple(prefix.shape) != SHAPE or prefix.dtype != torch.float32:
                raise ValueError('Retained scan output ABI differs')
            row = {'case': name, 'prefix_mismatches': int((~exact_mask(prefix, expected)).sum()),
                   'cpu_routes': evidence['cpu_routes'], 'npu_steps': len(evidence['npu_steps']), 'seconds': seconds}
            if diagnostic:
                state, index = carry
                if (tuple(state.shape) != (5, ROWS) or state.dtype != torch.int32
                        or tuple(index.shape) != (1,) or index.dtype != torch.int32):
                    raise ValueError('Retained scan diagnostic ABI differs')
                row.update(state_mismatches=int((state != expected_state).sum()), index_ok=index.item() == 64)
            elif carry:
                raise ValueError('Prefix-only entry unexpectedly returned carry outputs')
            rows.append(row)
    passed = not get_cpu_fallback() and all(
        not row['prefix_mismatches'] and not row.get('state_mismatches', 0) and row.get('index_ok', True)
        for row in rows)
    return {'status': 'passed_exact' if passed else 'failed', 'steps': len(entry['steps']), 'cases': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare', 'run'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--max-tactics', type=int, choices=(32, 48, 64, 96, 128), default=32)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--prefix-only', action='store_true', help='omit diagnostic outputs from the prepared entry')
    parser.add_argument('--reclaim-inactive-file', action='store_true', help='credit inactive file pages in the compiler guard')
    args = parser.parse_args()
    if args.phase == 'prepare':
        report = prepare(args.out, args.max_tactics, args.workers, prefix_only=args.prefix_only,
                         reclaim_inactive_file=args.reclaim_inactive_file)
    else:
        if args.fixture is None:
            parser.error('run requires --fixture')
        import torch
        torch.set_num_threads(2)
        report = run(args.out, args.fixture)
    (args.out / f'{args.phase}-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    return int(report['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())
