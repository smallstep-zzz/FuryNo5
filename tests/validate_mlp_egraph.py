"""One-shot bounded e-graph vs legacy experiment; no downloads or LLM calls."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time
import traceback

from tplmachine.io import digest, read_json, write_json, InputError


def adoption(old_id, new_id, fresh, failures):
    selected = next(c['candidate_id'] for c in fresh['cases'] if c['name']=='selected')
    return bool(old_id != new_id and selected == new_id and fresh['status']=='passed'
                and fresh['deployment_gate']['stable_measurements']
                and fresh['whole_model_latency_reduction'] >= .05 and not failures)


def run(output, retained):
    from tplmachine.research.mlp_egraph import propose as egraph
    from tplmachine.research.rules import propose as legacy
    from tplmachine.research.collection_policy import select_plans, POLICY
    from tplmachine.research.pipeline import run_queries
    from tplmachine.research.selection import select_measured_plan
    from tplmachine.research.backend import scope
    from tests.validate_selected_runtime import validate

    root = Path(output).resolve(); root.mkdir(parents=True, exist_ok=False)
    retained = Path(retained).resolve()
    metas = [read_json(p) for p in (retained/'prepared').glob('*/prepare.json')]
    query = metas[0]['workload']; contract = query['contract']
    old_plans = legacy(contract); new_plans, saturation = egraph(contract)
    if not saturation['saturated']:
        raise InputError('e-graph stopped at a resource limit; comparison is incomplete')
    fixed_old, _ = select_plans(old_plans, 3, query['query_id'])
    fixed_new, _ = egraph(contract, limit=3)
    groups = {'legacy_budget3': [old_plans[i] for i in fixed_old],
              'egraph_budget3': fixed_new, 'legacy_all': old_plans, 'egraph_all': new_plans}
    # Alternating process-local search comparisons, excluding compiler/device waits.
    def old_search():
        p = legacy(contract); return select_plans(p, 3, query['query_id'])
    funcs = {'legacy': old_search, 'egraph': lambda: egraph(contract, limit=3)}
    durations = {k: [] for k in funcs}
    for _ in range(20):
        for f in funcs.values(): f()
    for block in range(1000):
        order = list(funcs) if block%2 else list(reversed(funcs))
        for name in order:
            before = time.perf_counter_ns(); funcs[name]()
            durations[name].append(time.perf_counter_ns()-before)
    search = {k: {'mean_ns': statistics.fmean(v), 'median_ns': statistics.median(v),
                  'p95_ns': sorted(v)[949], 'runs': len(v)} for k, v in durations.items()}
    measurement = root/'measurements'; prepared = measurement/'prepared'
    prepared.mkdir(parents=True)
    # Read-only links reuse source-bound evidence and artifacts without overwriting.
    for path in (retained/'prepared').iterdir():
        if path.is_dir() and (path/'measurement.json').exists():
            (prepared/path.name).symlink_to(path, target_is_directory=True)
    policy = dict(POLICY, protocol_version='resident-whole-L2-mean-v1-b30')
    before = time.monotonic()
    good, bad = run_queries([query], measurement, {'mode': 'improvement',
        'candidate_search': 'mlp_egraph', 'candidates_per_query': 8,
        'measurement_policy': policy, 'prepared_queue_jobs': 8, 'device_batch_jobs': 1,
        'prepared_queue_bytes': 512*1024**2, 'window_budget_s': 1800,
        'device_hard_timeout_s': 300}, phase='bounded-egraph-validation')
    elapsed = time.monotonic()-before
    expected = read_json(measurement/'expected_environment.json')
    if expected != scope(policy['protocol_version']): raise InputError('environment changed')
    all_metas = [read_json(p) for p in prepared.glob('*/prepare.json')]
    baseline = next(m for m in all_metas if m['plan'] == asdict(old_plans[0]))
    decisions = {}
    for name, plans in groups.items():
        hashes = {digest(asdict(p)) for p in plans}
        subset = [m for m in all_metas if digest(m['plan']) in hashes]
        ids = {m['candidate_id'] for m in subset}
        decisions[name] = select_measured_plan(subset, [r for r in good if r['candidate_id'] in ids],
                                               expected, baseline_id=baseline['candidate_id'])
    write_json(root/'choices.json', decisions)
    full_old, full_new = decisions['legacy_all'], decisions['egraph_all']
    ids = {full_old['selected_candidate_id'], full_new['selected_candidate_id']}
    fresh = validate(root/'fresh-comparison', measurement, comparison={
        'baseline_id': full_old['selected_candidate_id'], 'candidate_ids': list(ids)})
    same = full_old['selected_candidate_id'] == full_new['selected_candidate_id']
    gate = fresh['deployment_gate']
    adopt = adoption(full_old['selected_candidate_id'], full_new['selected_candidate_id'], fresh, bad)
    result = {'status': 'passed' if fresh['status']=='passed' and not bad else 'completed_with_issues',
        'scope': 'one static BF16 two-block gated MLP; not full Qwen', 'llm_calls': 0,
        'saturation': saturation, 'search': search, 'preparation_measurement_s': elapsed,
        'retained_candidates': len(metas), 'admitted_candidates': len(good), 'failures': bad,
        'candidate_counts': {k: len(v) for k, v in groups.items()},
        'winner_ids': {k: d['selected_candidate_id'] for k, d in decisions.items()},
        'winner_region_mean_ns': {k: d['selected_duration_ns'] for k, d in decisions.items()},
        'same_budget_region_latency_reduction': 1-decisions['egraph_budget3']['selected_duration_ns']/decisions['legacy_budget3']['selected_duration_ns'],
        'same_full_search_winner': same, 'fresh_comparison': str(root/'fresh-comparison'),
        'fresh_latency_reduction': fresh['whole_model_latency_reduction'],
        'fresh_deployment_gate': gate, 'adopt_for_tested_contract': adopt,
        'default_search_changed': False,
        'reason': 'no new winning implementation' if same else
                  'eligible only for this validated contract' if adopt else 'gain/validation gate not met'}
    write_json(root/'summary.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True); parser.add_argument('--retained', required=True)
    parser.add_argument('--background-job', help='Owned continuous supervisor job to pause during acceptance')
    parser.add_argument('--background-state', help='Its state.json containing the active campaign root')
    args = parser.parse_args()
    if Path(args.output).exists(): parser.error('preserve existing evidence; choose a new output directory')
    if bool(args.background_job) != bool(args.background_state):
        parser.error('background-job and background-state must be supplied together')
    try:
        if args.background_job:
            from tplmachine.research.isolation import pause_background
            from tplmachine.research.jobs import wait
            with pause_background(args.background_job) as paused:
                active = read_json(args.background_state).get('active')
                if not active: raise InputError('no owned active campaign to drain')
                wait(Path(active)/'job')
                result = run(args.output, args.retained)
                write_json(Path(args.output)/'isolation.json', dict(paused, drained_wave=active,
                    background_resumes_after_exit=True))
        else:
            result = run(args.output, args.retained)
    except Exception as exc:
        result = {'status': 'failed', 'error': type(exc).__name__, 'message': str(exc)[:1000],
                  'traceback': traceback.format_exc()[-5000:]}
        write_json(Path(args.output)/'failure.json', result)
    print(json.dumps(result), flush=True)
    return 0 if result['status']=='passed' else 1


if __name__ == '__main__': raise SystemExit(main())
