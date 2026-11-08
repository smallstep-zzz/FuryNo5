"""Hardware batch check: fresh measurements -> sealed choice -> complete small model.

Run with the installed RNGD SDK Python, not unittest discovery. No downloads,
LLM calls, hidden CPU model fallback, or old measurement scope overrides.
"""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import time
import traceback

from tplmachine.io import read_json, write_json, file_digest, InputError


def validate(root, prepared_run=None, semantic_policy=False, comparison=None):
    from tplmachine.torch_backend import setup
    from tplmachine.research.collection_policy import POLICY, statistics_for
    from tplmachine.research.l2_collect import make_query
    from tplmachine.research.pipeline import run_queries
    from tplmachine.research.rules import SchedulePlan
    from tplmachine.research.fixtures import load_fixture
    from tplmachine.research.l2_rules import runtime_args, oracle, compare
    from tplmachine.research.selection import select_measured_plan
    from tplmachine.research.selected_runtime import prepare_selected
    from fxbex.settings import npu_lock

    torch, ft = setup()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = {'status': 'running', 'llm_calls': 0, 'cpu_fallback_enabled': False,
              'fusion': 8, 'mesh': 'Single', 'dtype': 'bfloat16',
              'validation_runner_sha256': file_digest(__file__),
              'model_scope': 'complete two-block synthetic gated-MLP; not full Qwen',
              'physical_fusion': 'unknown', 'cases': []}
    write_json(root / 'summary.json', report)
    policy = dict(POLICY, protocol_version='resident-whole-L2-mean-v1-b30')
    # One ABI and shared static weights suffice to test whole-model composition.
    query = make_query(root, 'gated_mlp',
                       {'rows': 1, 'hidden': 128, 'intermediate': 256, 'activation': 'silu'},
                       'bfloat16', {'kind': 'boundary_case', 'repo': 'local/two-block-gated-mlp'})
    plans = [SchedulePlan(), SchedulePlan(pack_gate=True), SchedulePlan(partitioned=True)]
    before = time.monotonic()
    measurement_root = Path(prepared_run).resolve() if prepared_run else root / 'measurements'
    if prepared_run:
        # Read-only reuse: selection still rechecks every artifact and environment.
        records = [read_json(p) for p in (measurement_root / 'prepared').glob('*/measurement.json')]
        good = [r for r in records if r.get('status') == 'measured']
        bad = [r for r in records if r.get('status') != 'measured']
        if not good:
            raise InputError('prepared run contains no measured candidates')
        metas = [read_json(p) for p in (measurement_root / 'prepared').glob('*/prepare.json')]
        query = metas[0]['workload']
    else:
        good, bad = run_queries([query], measurement_root, {
        'measurement_policy': policy, 'candidates_per_query': len(plans),
        'candidate_plans': {query['query_id']: [asdict(p) for p in plans]},
        'prepared_queue_jobs': 3, 'device_batch_jobs': 1,
        'prepared_queue_bytes': 256 * 1024**2, 'window_budget_s': 900,
            'device_hard_timeout_s': 300}, phase='selected-runtime-validation')
    report.update(preparation_and_measurement_s=time.monotonic() - before,
                  admitted_candidates=len(good), candidate_failures=bad)
    write_json(root / 'summary.json', report)
    report['measurement_root'] = str(measurement_root)
    report['block_input_shape'] = query['contract']['inputs'][0]['shape']
    expected = read_json(measurement_root / 'expected_environment.json')
    metas = [read_json(p) for p in (measurement_root / 'prepared').glob('*/prepare.json')]
    baseline = next(m for m in metas if (m['candidate_id'] == comparison['baseline_id']
                    if comparison else m['plan'] == asdict(SchedulePlan())))
    choice_metas = [m for m in metas if not comparison or m['candidate_id'] in comparison['candidate_ids']]
    choice_rows = [r for r in good if not comparison or r['candidate_id'] in comparison['candidate_ids']]
    decision = select_measured_plan(choice_metas, choice_rows, expected, baseline_id=baseline['candidate_id'])
    if semantic_policy:
        from tplmachine.contracts import Registry
        from tplmachine.io import digest
        from tplmachine.research.tuning import registry_snapshot, retune_requests, shortlist
        registry = Registry(root / 'implementations.json')
        region = query['contract']  # Whole typed MLP, not three separate matmuls.
        before = registry_snapshot(registry, [region], expected, expected)
        for meta in metas:
            if meta['candidate_id'] not in decision['accepted_measurement_sha256']:
                continue
            registry.register({'id': meta['candidate_id'], 'contract': region,
                'source_hash': digest(meta['source_files']), 'dependencies': [],
                'compiler': expected, 'tests': ['independent_oracle', 'official_trace'],
                'evidence': {'numerical_passed': True, 'measurement_sha256':
                    decision['accepted_measurement_sha256'][meta['candidate_id']]},
                'unsupported': ['changed shape/dtype/state/environment without revalidation']})
        after = registry_snapshot(registry, [region], expected, expected)
        # No estimator value is fabricated. Baseline + unknown packed candidate
        # exercise bounded exploration; existing measured admission decides.
        ordered = [baseline] + sorted([m for m in metas if m != baseline],
            key=lambda m: (not m['plan']['pack_gate'], m['candidate_id']))
        indices, policy_report = shortlist([SchedulePlan(**m['plan']) for m in ordered],
                                         2, {}, digest(expected))
        ids = {ordered[i]['candidate_id'] for i in indices}
        decision = select_measured_plan([m for m in metas if m['candidate_id'] in ids],
            [r for r in good if r['candidate_id'] in ids], expected,
            baseline_id=baseline['candidate_id'])
        write_json(root / 'semantic_policy.json', {'shortlist': policy_report,
            'retuning': retune_requests(before, after),
            'unchanged_registry': retune_requests(after, after),
            'registered_implementations': len(registry.entries()),
            'retained_measurements': str(measurement_root),
            'serving_contract': 'sealed measured decision; no search/compile/training'})
    selected = next(m for m in metas if m['candidate_id'] == decision['selected_candidate_id'])
    write_json(root / 'decision.json', decision)
    baseline_decision = select_measured_plan([baseline],
        [r for r in good if r['candidate_id'] == baseline['candidate_id']], expected,
        baseline_id=baseline['candidate_id'])
    partitioned = next(m for m in metas if m['plan'] == asdict(SchedulePlan(partitioned=True)))
    partitioned_decision = select_measured_plan([partitioned],
        [r for r in good if r['candidate_id'] == partitioned['candidate_id']], expected,
        baseline_id=partitioned['candidate_id'])
    data = load_fixture(query['fixture'])
    args = tuple(data['args'])
    dynamic = [args[0], (args[0] * .625 + .125).to(torch.bfloat16)]
    references = []
    for x in dynamic:
        first, _ = oracle(query['contract'], (x, *args[1:]))
        final, _ = oracle(query['contract'], (first, *args[1:]))
        references.append(final)

    class TwoBlockModel:
        """Static packing/H2D only here; forward uses resident NPU tensors."""
        def __init__(self, meta, choice):
            self.runtime = prepare_selected(choice, meta, expected)
            packed = runtime_args(query['contract'], SchedulePlan(**meta['plan']), args)
            self.weights = tuple(t.to('furiosa:0') for t in packed[1:])
            ft.current_stream(torch.device('furiosa:0')).synchronize()

        def __call__(self, x):
            first = self.runtime(x, *self.weights)
            return self.runtime(first, *self.weights)

        def close(self):
            self.runtime.close()
            self.weights = ()

    models = {}
    with npu_lock(), torch.inference_mode():
        try:
            device_inputs = [x.to('furiosa:0') for x in dynamic]
            for name, meta, choice in [('baseline', baseline, baseline_decision),
                                       ('selected', selected, decision),
                                       ('partitioned_control', partitioned, partitioned_decision)]:
                before = time.monotonic()
                model = TwoBlockModel(meta, choice)
                models[name] = model
                case = {'name': name, 'load_and_static_prepare_s': time.monotonic() - before,
                        'candidate_id': meta['candidate_id'], 'plan': meta['plan'],
                        'logical_static_weight_bytes': sum(t.numel() * t.element_size() for t in model.weights),
                        'programs_per_block': len(meta['execution_dag']),
                        'numerical': [], 'block_trace_audits': []}
                report['cases'].append(case)
                for x, reference in zip(device_inputs, references):
                    case['numerical'].append(compare(model(x), reference, query['contract']['precision']))
                # Trace every stage in both complete-model blocks, with fresh files.
                value = device_inputs[0]
                for block in range(2):
                    value, audit = model.runtime.profile_call(value, *model.weights,
                        trace_dir=root / f'{name}-block-{block}-trace')
                    case['block_trace_audits'].append(audit)
                case['last_execution'] = model.runtime.last_execution
                case['trace_numerical'] = compare(value, references[0], query['contract']['precision'])
                for _ in range(15):
                    model(device_inputs[0])
                write_json(root / 'summary.json', report)
            # Paired order alternates; no profiler, compilation, CPU math or H2D in window.
            blocks = {key: [] for key in models}
            repeats = {}
            for key, model in models.items():
                start = time.monotonic_ns()
                for _ in range(5):
                    model(device_inputs[0])
                call_ns = (time.monotonic_ns() - start) / 5
                repeats[key] = max(1, min(1024, int(40_000_000 / call_ns) + 1))
            order = list(models)
            for block in range(30):
                for key in order[block % len(order):] + order[:block % len(order)]:
                    start = time.monotonic_ns()
                    for _ in range(repeats[key]):
                        models[key](device_inputs[0])
                    blocks[key].append({'execution_count': repeats[key], 'elapsed_ns': time.monotonic_ns() - start})
            for case in report['cases']:
                case['repeated_latency'] = statistics_for(blocks[case['name']])
            write_json(root / 'repeated_blocks.json', blocks)
        finally:
            for model in models.values():
                model.close()
            models.clear()
            gc.collect()
    passed = all(all(n['passed'] for n in c['numerical']) and c['trace_numerical']['passed']
                 and all(a['status'] == 'npu_trace_observed' for a in c['block_trace_audits'])
                 for c in report['cases'])
    by_name = {c['name']: c for c in report['cases']}
    ratio = (by_name['baseline']['repeated_latency']['duration_mean_ns'] /
             by_name['selected']['repeated_latency']['duration_mean_ns'])
    gain = 1 - 1 / ratio
    stable = all(c['repeated_latency']['relative_half_drift'] <= .10
                 and c['repeated_latency']['relative_mean_error_estimate'] <= .03
                 for c in (by_name['baseline'], by_name['selected']))
    report.update(status='passed' if passed else 'failed',
                  whole_model_baseline_over_selected_speed_ratio=ratio,
                  whole_model_latency_reduction=gain,
                  deployment_gate={'min_whole_model_gain': .05, 'stable_measurements': stable,
                      'recommendation': 'candidate_eligible' if passed and stable and gain >= .05 else 'retain_baseline',
                      'applied_automatically': False},
                  performance_claim='paired observed means; no global optimality or statistical significance claim',
                  wall_s=time.monotonic() - started)
    write_json(root / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--prepared-run', help='Read-only reuse of this source/environment measurement directory')
    parser.add_argument('--semantic-policy', action='store_true', help='Validate semantic registry and bounded shortlist before frozen serving')
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error('output already exists; preserve evidence and choose a fresh directory')
    try:
        result = validate(args.output, args.prepared_run, args.semantic_policy)
    except Exception as exc:
        result = {'status': 'failed', 'error': type(exc).__name__, 'message': str(exc)[:1500],
                  'traceback': traceback.format_exc()[-5000:]}
        root = Path(args.output)
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / 'failure.json', result)
    print(json.dumps({'status': result['status'], 'output': str(Path(args.output).resolve()),
                      'error': result.get('message'), 'wall_s': result.get('wall_s')}), flush=True)
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
