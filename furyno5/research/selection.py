"""Offline whole-layer measured selection and exact prepared-artifact binding."""
import math

from ..evidence import admit
from ..io import InputError, digest
from .l2_runtime import verify


def _metadata(meta):
    workload = meta['workload']
    return {key: meta.get(key) for key in (
        'candidate_id', 'query_id', 'artifact_sha256', 'artifact_files',
        'execution_dag', 'plan', 'fixture_sha256', 'input_binding_sha256',
        'runtime_input_specs', 'runtime_binding_sha256', 'runtime_fixture_sha256',
        'compiler_options', 'cpu_oracle_passed')} | {
            'workload': {key: workload.get(key) for key in (
                'query_id', 'model', 'fixture_sha256', 'contract')}}


def _logical_scope(meta):
    workload = meta['workload']
    scope = {'query_id': meta['query_id'], 'model': workload['model'],
             'fixture_sha256': meta['fixture_sha256'],
             'input_binding_sha256': meta['input_binding_sha256'],
             'contract_sha256': digest(workload['contract'])}
    if (not all(scope.values()) or workload['query_id'] != scope['query_id']
            or workload['fixture_sha256'] != scope['fixture_sha256']):
        raise InputError('prepared logical binding is incomplete or inconsistent')
    return scope


def select_measured_plan(metas, rows, expected_environment, *, baseline_id, min_gain=.05):
    """Select admitted arithmetic mean latency; predictions cannot activate code."""
    if not isinstance(expected_environment, dict) or not expected_environment:
        raise InputError('nonempty expected environment required')
    if type(min_gain) not in (int, float) or not math.isfinite(min_gain) or not 0 <= min_gain < 1:
        raise InputError('min_gain must be in [0, 1)')
    prepared = {}
    for meta in metas:
        candidate = meta['candidate_id']
        if candidate in prepared:
            raise InputError('duplicate prepared candidate')
        prepared[candidate] = meta
    if baseline_id not in prepared:
        raise InputError('prepared baseline required')
    scope = _logical_scope(prepared[baseline_id])
    accepted, rejected, seen = {}, [], set()
    for row in rows:
        candidate = row.get('candidate_id')
        if candidate in seen:
            raise InputError('duplicate measured candidate')
        seen.add(candidate)
        meta = prepared.get(candidate)
        reasons = list(admit(row, expected_environment)['reasons'])
        if meta is None:
            reasons.append('prepared_candidate_missing')
        else:
            if _logical_scope(meta) != scope:
                reasons.append('logical_scope_mismatch')
            if meta.get('cpu_oracle_passed') is not True:
                reasons.append('cpu_oracle')
            if not verify(meta):
                reasons.append('artifact_integrity')
            if any(row.get(key) != scope[key] for key in ('query_id', 'model', 'input_binding_sha256')):
                reasons.append('measurement_binding')
            if row.get('artifact_sha256') != meta.get('artifact_sha256'):
                reasons.append('measurement_artifact')
        duration = row.get('duration_ns')
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            reasons.append('mean_duration')
        if row.get('contract', {}).get('statistic') != 'arithmetic_mean_of_equal_repeat_blocks':
            reasons.append('mean_statistic')
        if reasons:
            rejected.append({'candidate_id': candidate, 'reasons': reasons})
        else:
            accepted[candidate] = row
    if baseline_id not in accepted:
        raise InputError('admitted measured baseline required')
    best = min(accepted, key=lambda candidate: (
        accepted[candidate]['duration_ns'], candidate != baseline_id, candidate))
    baseline_duration = accepted[baseline_id]['duration_ns']
    if accepted[best]['duration_ns'] > baseline_duration * (1 - min_gain):
        best = baseline_id
    meta, row = prepared[best], accepted[best]
    decision = {'schema': 'tplmachine.measured-plan-selection.v1', **scope,
        'expected_environment_sha256': digest(expected_environment),
        'baseline_candidate_id': baseline_id, 'baseline_duration_ns': baseline_duration,
        'selected_candidate_id': best, 'selected_duration_ns': row['duration_ns'],
        'selected_artifact_sha256': meta['artifact_sha256'],
        'selected_execution_dag_sha256': digest(meta.get('execution_dag')),
        'selected_metadata_sha256': digest(_metadata(meta)),
        'selected_measurement_sha256': digest(row),
        'accepted_measurement_sha256': {candidate: digest(value) for candidate, value in accepted.items()},
        'relative_latency_reduction': 1 - row['duration_ns'] / baseline_duration,
        'min_gain': min_gain, 'rejected': rejected,
        'objective': 'whole_layer_resident_inputs_to_completed_output_mean_ns',
        'model_validation': 'required', 'runtime_execution': 'not_run'}
    return decision | {'decision_sha256': digest(decision)}


def verify_binding(decision, meta, expected_environment):
    """Fail before loading if the selected artifact, contract or scope changed."""
    content = {key: value for key, value in decision.items() if key != 'decision_sha256'}
    if decision.get('decision_sha256') != digest(content):
        raise InputError('selection decision hash mismatch')
    if decision.get('expected_environment_sha256') != digest(expected_environment):
        raise InputError('selection environment mismatch')
    if any(decision.get(key) != value for key, value in _logical_scope(meta).items()):
        raise InputError('selection logical binding mismatch')
    if (decision.get('selected_candidate_id') != meta.get('candidate_id')
            or decision.get('selected_artifact_sha256') != meta.get('artifact_sha256')
            or decision.get('selected_execution_dag_sha256') != digest(meta.get('execution_dag'))
            or decision.get('selected_metadata_sha256') != digest(_metadata(meta))
            or meta.get('cpu_oracle_passed') is not True or not verify(meta)):
        raise InputError('selected prepared artifact mismatch')
    return {'decision_sha256': decision['decision_sha256'],
            'selected_candidate_id': meta['candidate_id'],
            'selected_artifact_sha256': meta['artifact_sha256'],
            'execution_dag_sha256': decision['selected_execution_dag_sha256'],
            'environment_sha256': digest(expected_environment), 'binding_verified': True}


def main():
    """Mechanical decision creation from retained measurements; never uses the NPU."""
    import argparse
    import json
    from pathlib import Path
    from ..io import read_json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root');p.add_argument('--baseline',required=True)
    p.add_argument('--output',required=True);p.add_argument('--min-gain',type=float,default=.05)
    args=p.parse_args();root=Path(args.root)
    baseline=read_json(root/'prepared'/args.baseline/'prepare.json')
    logical=_logical_scope(baseline);metas=[];rows=[]
    for path in sorted((root/'prepared').glob('*/prepare.json')):
        meta=read_json(path)
        if _logical_scope(meta)!=logical:continue
        metas.append(meta)
        measurement=path.with_name('measurement.json')
        if measurement.exists():rows.append(read_json(measurement))
    decision=select_measured_plan(metas,rows,read_json(root/'expected_environment.json'),
                                  baseline_id=args.baseline,min_gain=args.min_gain)
    # Decisions are immutable: never overwrite an earlier signed-off selection.
    with Path(args.output).open('x') as out:json.dump(decision,out,indent=2)
    print(json.dumps({k:decision[k] for k in ('selected_candidate_id','selected_artifact_sha256',
        'selected_duration_ns','relative_latency_reduction','decision_sha256')}))


if __name__=='__main__':main()
