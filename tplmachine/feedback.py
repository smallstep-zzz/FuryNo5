"""Select only comparable measured trials; never turn a microbenchmark into model approval."""
import math
import statistics
from .io import InputError, digest


def select_measured(trials, observations, scope, *, baseline='materialized', min_gain=0.05):
    if not 0 <= min_gain < 1:
        raise InputError('min_gain must be in [0, 1)')
    if not isinstance(scope, dict) or not scope:
        raise InputError('nonempty hardware/compiler/workload scope required')
    fingerprint = digest(scope)
    modes = {t['input_mode'] for t in trials}
    if baseline not in modes:
        raise InputError('baseline must be a candidate')
    accepted, rejected = {}, []
    for row in observations:
        mode = row.get('input_mode')
        samples = row.get('samples_s', [])
        valid = (row.get('scope_sha256') == fingerprint and mode in modes
                 and row.get('exact_match') is True
                 and type(row.get('npu_tasks')) is int and row['npu_tasks'] > 0
                 and all(type(row.get(k)) is int and row[k] == 0 for k in (
                     'cpu_routes','unknown_graphs','compiler_calls_during_measurement'))
                 and isinstance(samples, list) and len(samples) >= 5
                 and all(type(s) in (int, float) and math.isfinite(s) and s > 0 for s in samples))
        if not valid:
            rejected.append({'input_mode': mode, 'reason': 'scope or correctness/trace/repetition gate'})
            continue
        if mode in accepted:
            raise InputError('duplicate measured candidate; deduplicate before selection')
        accepted[mode] = statistics.median(samples)
    selected, gain = baseline, None
    if baseline in accepted:
        best = min(accepted, key=lambda mode: (accepted[mode], mode != baseline, mode))
        gain = 1 - accepted[best] / accepted[baseline]
        if gain >= min_gain:
            selected = best
    return {'schema': 'tplmachine.measured-selection.v1', 'scope_sha256': fingerprint,
            'selected': selected, 'baseline': baseline, 'median_s': accepted,
            'relative_latency_reduction': gain, 'rejected': rejected,
            'hardware_measured': bool(accepted), 'deployable': False,
            'integration_required': True, 'llm_calls': 0,
            'reason': 'measured feature only; model correctness, history, replay and packaging gates remain'}


def select_configuration(verified, *, min_gain=.05, baseline_config=None):
    """Rank configurations from already-gated same-workload trials, never model approval."""
    if not 0<=min_gain<1:raise InputError('invalid gain threshold')
    if any(type(r.get('seconds')) not in (int,float) or not math.isfinite(r['seconds']) or r['seconds']<=0 for r in verified):
        raise InputError('configuration timings must be finite positive medians')
    # Legacy wrapper default only; generic callers supply their actual baseline.
    baseline_config=baseline_config or {'rows':16,'input_mode':'materialized'}
    baseline=next((r for r in verified if all(r.get(k)==v for k,v in baseline_config.items())),None)
    if baseline is None:return None
    best=min(verified,key=lambda r:r['seconds'])
    if best['seconds']>baseline['seconds']*(1-min_gain):best=baseline
    return {k:best[k] for k in ('rows','input_mode')}
