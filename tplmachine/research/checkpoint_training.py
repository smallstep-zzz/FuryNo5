"""Stop-point inventory, deduplicated failure packets and evidence-only predictor comparison."""
import argparse
import collections
import statistics
import time
from pathlib import Path

from ..io import read_json, write_json, digest, InputError


def failure_key(row):
    text = str(row.get('message', row.get('reasons', row.get('error', '')))).lower()
    for needle, cause in [('addmm', 'addmm_import'),
                          ('native_layer_norm', 'normalization_import_or_capture'),
                          ('native_batch_norm', 'normalization_import_or_capture'),
                          ('given normalized_shape', 'normalization_axis_capture'),
                          ('size of tensor a', 'normalization_axis_capture'),
                          ('failed to deserialize cached output', 'compiler_cache_abi'),
                          ('cpu semantics', 'candidate_changes_oracle'),
                          ('trace incomplete', 'trace_missing'),
                          ('numerical', 'numerical_mismatch'),
                          ('tactickernel', 'tactic_lowering'),
                          ('unstable', 'timing_unstable')]:
        if needle in text:
            return cause
    return row.get('stage', 'unclassified')


def partition(rows, old_rows=()):
    """Disjoint canonical queries before binding-specific ranking groups are made."""
    train = [r for r in rows if r['split'] == 'train']
    seen = {r.get('canonical_query_id', r['query_id']) for r in train + list(old_rows)}
    old_groups = {r['leakage_group'] for r in train + list(old_rows)}
    valid = [r for r in rows if r['split'] == 'validation'
             and r['query_id'] not in seen and r['leakage_group'] not in old_groups]
    groups = sorted({r['leakage_group'] for r in valid})
    if len(groups) < 2:
        raise InputError('need at least two unseen validation architecture groups')
    holdout = set(groups[::2])
    def bound(items):
        return [dict(r, canonical_query_id=r['query_id'],
                     query_id=digest([r['query_id'], r['input_binding_sha256']])) for r in items]
    return bound(train), bound([r for r in valid if r['leakage_group'] not in holdout]), bound([r for r in valid if r['leakage_group'] in holdout])


def inventory(root, output):
    from ..evidence import admit
    root, output = Path(root), Path(output)
    manifest = read_json(root/'collection_manifest.json')
    models = []
    for item in manifest['models']:
        path = root/'dataset/models'/item['repo'].replace('/', '--')
        marker = read_json(path/'complete.json') if (path/'complete.json').exists() else {}
        models.append({'model': item['repo'], 'revision': item['revision'], 'split': item['split'],
                       'complete': marker.get('status') == 'processed' and marker.get('remaining_candidates') == 0,
                       'remaining_candidates': marker.get('remaining_candidates'),
                       'extraction_retained': (path/'fixtures.json').exists(), 'checkpoint': str(path)})
    accepted, rejected, duplicates = [], [], []
    paths = {}
    seen = set()
    for path in sorted((root/'dataset/measurements').glob('*/prepared/*/measurement.json')):
        row = read_json(path)
        check = admit(row, row.get('expected_environment'))
        samples = row.get('samples_ns', [])
        if check['accepted']:
            median = statistics.median(samples)
            if statistics.median(abs(v-median) for v in samples)/median > .20:
                check = {'accepted': False, 'reasons': ['relative_MAD_over_20_percent']}
        if not check['accepted']:
            rejected.append({'path': str(path), 'reasons': check['reasons']})
            continue
        key = (row['query_id'], row['artifact_sha256'], row['input_binding_sha256'], digest(row['observed_environment']))
        if key in seen:
            duplicates.append(str(path))
            continue
        seen.add(key)
        accepted.append(row)
        paths[(row['model'], row['candidate_id'])] = str(path)
    scopes = collections.Counter(digest(r['observed_environment']) for r in accepted)
    selected_scope = scopes.most_common(1)[0][0] if scopes else None
    selected = [r for r in accepted if digest(r['observed_environment']) == selected_scope]
    failures = {}
    for path in sorted((root/'dataset/measurements').glob('*/prepared/*/failure.json')):
        row = read_json(path)
        job_path = path.with_name('job.json')
        job = read_json(job_path) if job_path.exists() else {}
        contract = job.get('workload', {}).get('contract', {})
        # Shape/dtype constraints remain explicit subgroups; one implementation per root cause.
        key = failure_key(row)
        group = failures.setdefault(key, {'count': 0, 'representatives': {}, 'members': []})
        signature = digest({'contract': contract, 'plan': job.get('plan')})
        group['count'] += 1
        group['members'].append(str(path))
        group['representatives'].setdefault(signature, {'failure': str(path), 'job': str(job_path),
            'family': contract.get('family'), 'inputs': contract.get('inputs'), 'plan': job.get('plan')})
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'accepted_paths.json', [paths[(r['model'], r['candidate_id'])] for r in selected])
    write_json(output/'failure_groups.json', failures)
    write_json(output/'resume_manifest.json', {'root': str(root), 'models': models,
        'resume': ['python', '-m', 'tplmachine.research.diverse_collection', 'run', str(root), '--no-deadline'],
        'requires_explicit_stop_removal': True, 'completed_measurements_reused_by_hash': True,
        'unrelated_followup_stays_stopped': True})
    report = {'time_unix': time.time(), 'models_total': len(models),
        'models_completed': sum(m['complete'] for m in models),
        'models_remaining': sum(not m['complete'] for m in models),
        'measured_models': len({r['model'] for r in accepted}), 'accepted_unique_records': len(accepted),
        'training_scope_records': len(selected), 'rejected_records': len(rejected),
        'exact_duplicates': len(duplicates), 'scope_counts': dict(scopes),
        'failure_groups': {k: {'count': v['count'], 'distinct_contract_plans': len(v['representatives'])} for k, v in failures.items()},
        'rejected': rejected, 'raw_data_deleted': False,
        'scope': 'stateless extracted graph candidates; not whole-model NPU support'}
    write_json(output/'inventory.json', report)
    return report


def fit(checkpoint, output, baseline):
    import subprocess
    import sys
    from .learning import train, smoke, predict, metrics
    checkpoint, output, baseline = Path(checkpoint), Path(output), Path(baseline)
    rows = [read_json(path) for path in read_json(checkpoint/'accepted_paths.json')]
    old = read_json(baseline/('training_index.json' if (baseline/'training_index.json').exists() else 'train_rows.json'))
    train_rows, valid_rows, holdout = partition(rows, old)
    if not train_rows or not valid_rows or not holdout:
        raise InputError('insufficient leakage-free train/validation/holdout rows')
    output.mkdir(parents=True, exist_ok=False)
    # Tiny CPU test and fresh-process reload must succeed before the real fit.
    smoke(output/'smoke')
    result = train(train_rows, valid_rows, output/'predictor', threads=8)
    write_json(output/'predictor/training_index.json', [{k:r[k] for k in
        ('query_id','canonical_query_id','leakage_group','model','source_path')} for r in train_rows])
    subprocess.run([sys.executable, '-m', 'tplmachine.research.learning', 'reload-check',
        str(output/'predictor'), str(output/'predictor/validation_rows.json')], check=True)
    before = metrics(holdout, predict(baseline, holdout), rank=read_json(baseline/'snapshot.json')['models'][read_json(baseline/'snapshot.json').get('selected_ranking', read_json(baseline/'snapshot.json')['selected'])]['type']=='pairwise_ranker')
    after_name = result['selected_ranking']
    after = metrics(holdout, predict(output/'predictor', holdout), rank=result['models'][after_name]['type']=='pairwise_ranker')
    baseline_rows = train_rows
    from .learning import analytical_fit, analytical_predict
    analytical = metrics(holdout, analytical_predict(analytical_fit(baseline_rows), holdout))
    write_json(output/'holdout_rows.json', holdout)
    report = {'status': 'completed', 'baseline': str(baseline), 'new_predictor': str(output/'predictor'),
        'train_rows': len(train_rows), 'selection_rows': len(valid_rows), 'holdout_rows': len(holdout),
        'holdout_architecture_groups': len({r['leakage_group'] for r in holdout}),
        'previous_predictor': before, 'new_predictor_metrics': after, 'same_data_M0': analytical,
        'selected': after_name, 'training_wall_s': result['wall_s'], 'test_labels_used_for_fit': False,
        'holdout_frozen_before_fit': True, 'promoted': False,
        'holdout_scope':'recorded architecture-configuration groups; unseen broader backbone families not established',
        'scope': 'predictor selection regret on measured candidates; not whole-model speedup',
        'mean_regret_delta': after['mean_top1_regret']-before['mean_top1_regret'] if before['mean_top1_regret'] is not None and after['mean_top1_regret'] is not None else None}
    write_json(output/'comparison.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['inventory', 'fit'])
    p.add_argument('root'); p.add_argument('output'); p.add_argument('--baseline')
    a = p.parse_args()
    result = inventory(a.root, a.output) if a.action == 'inventory' else fit(a.root, a.output, a.baseline)
    print(__import__('json').dumps({k:v for k,v in result.items() if k!='rejected'}))


if __name__ == '__main__':
    main()
