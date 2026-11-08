"""Offline semantic candidate policy; never a compiler scheduler or runtime selector."""
from dataclasses import asdict
import math

from ..io import InputError, digest


def aten_contract(candidate):
    """Canonicalize only aliases already validated by plan_aten_call.

    Linear keeps its transposed weight ABI and fused FP32 bias semantics. Shapes,
    strides and output rounding remain part of the key; no algebraic reassociation.
    """
    from ..aten import AtenCandidate, RULES
    if not isinstance(candidate, AtenCandidate) or candidate.target not in RULES:
        raise InputError('a validated ATen candidate is required')
    operation = {'mm': 'matmul', 'bmm': 'batched_matmul',
                 'linear': 'linear', 'batch_linear': 'batched_linear'}.get(candidate.kind)
    if operation is None:
        raise InputError('unknown validated ATen semantics')
    return {'schema': 'tclmachine.semantic-region.v1', 'operation': operation,
            'inputs': [asdict(x) for x in candidate.inputs],
            'output_shape': list(candidate.output_shape),
            'input_dtype': 'bfloat16', 'accumulator_dtype': 'float32',
            'output_dtype': 'bfloat16', 'bias_before_output_rounding': len(candidate.inputs) == 3,
            'mutation': 'none', 'alias': 'fresh_output', 'state': 'stateless'}


def registry_snapshot(registry, regions, compiler, environment):
    """Pure lookup: region contracts may describe an op or a whole typed subgraph.

    Environment includes SDK/compiler, hardware, fusion, precision and policy.
    Executable bindings/weights are still checked by measured selection, not here.
    """
    if not environment:
        raise InputError('explicit optimization environment required')
    matches = {}
    for entry in registry.entries():
        if entry['compiler'] == compiler:
            matches.setdefault(digest(entry['contract']), {})[entry['id']] = digest(entry)
    return {'schema': 'tclmachine.region-registry-snapshot.v1',
            'environment_sha256': digest(environment), 'compiler': compiler,
            'regions': {digest(contract): {
                'contract': contract,
                'implementations': matches.get(digest(contract), {})}
                        for contract in regions}}


def retune_requests(previous, current):
    """Affected contracts only. New evidence never mutates a frozen serving plan."""
    if current.get('schema') != 'tclmachine.region-registry-snapshot.v1' or (
            previous and previous.get('schema') != current['schema']):
        raise InputError('unknown registry snapshot')
    old = previous or {'regions': {}}
    env_changed = any(old.get(k) != current[k] for k in ('compiler', 'environment_sha256'))
    changed = []
    for key, region in sorted(current['regions'].items()):
        before = old['regions'].get(key)
        reason = ('new_region' if before is None else 'environment_changed' if env_changed
                  else 'implementation_set_changed' if before != region else None)
        if reason:
            changed.append({'region_sha256': key, 'reason': reason,
                            'implementation_ids': sorted(region['implementations']),
                            'action': 'offline_compare_with_unchanged_baseline'})
    return {'schema': 'tclmachine.retune-requests.v1', 'requests': changed,
            'serving_plans_modified': False, 'runtime_promotion': False}


def cost_hint(plan, observation, environment):
    """Adapt CostEstimator output without treating estimates as measured labels.

    Evaluate the source for this exact plan first; do not reuse a matrix-only
    estimate for a whole region. None preserves unknown/exploration behavior.
    """
    source = {'official_estimator': 'official', 'learned_surrogate': 'surrogate'}.get(
        observation.get('value_origin'))
    value = observation.get('estimated_cycles')
    if (source is None or observation.get('unit') != 'cycles'
            or type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
        return None
    if not environment:
        raise InputError('explicit estimate environment required')
    return {'plan_sha256': digest(asdict(plan)), 'environment_sha256': digest(environment),
            'source': source, 'unit': 'cycles', 'value': value,
            'model_version': observation.get('model_version'),
            'explore': source == 'surrogate', 'runtime_promotion': False}


def shortlist(plans, limit, estimates, environment_sha256):
    """Keep baseline, reserve an unestimated exploration slot, then rank estimates.

    Estimates must share source/unit and the exact environment, and be keyed by
    the plan digest. They buy measurement order, never correctness or deployment.
    """
    if not plans or type(limit) is not int or limit < 1:
        raise InputError('nonempty plans and positive integer budget required')
    if len({digest(asdict(p)) for p in plans}) != len(plans):
        raise InputError('duplicate candidate plans')
    if not environment_sha256:
        raise InputError('estimate environment required')
    valid, rejected, groups, explore = {}, [], set(), set()
    for index, plan in enumerate(plans):
        key = digest(asdict(plan))
        row = estimates.get(key)
        if row is None:
            continue
        value = row.get('value')
        if (row.get('environment_sha256') != environment_sha256
                or row.get('plan_sha256') != key
                or row.get('source') not in ('official', 'surrogate')
                or row.get('unit') not in ('cycles', 'ns')
                or type(row.get('explore', False)) is not bool
                or type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            rejected.append(index)
            continue
        valid[index] = value
        groups.add((row['source'], row['unit']))
        if row.get('explore', False):
            explore.add(index)
    # A surrogate ns value and official cycles value are not comparable.
    if len(groups) > 1:
        raise InputError('shortlist estimates must use one source and unit')
    budget = min(limit, len(plans))
    chosen = [0]
    unknown = [i for i in range(1, len(plans)) if i not in valid]
    exploration = [i for i in range(1, len(plans)) if i in unknown or i in explore]
    if exploration and budget > 1:
        chosen.append(exploration[0])
    for index in sorted(valid, key=lambda i: (valid[i], i)) + unknown:
        if len(chosen) >= budget:
            break
        if index not in chosen:
            chosen.append(index)
    return chosen, {'version': 'baseline-estimate-exploration-v1', 'baseline_index': 0,
                    'selected_indices': chosen, 'rejected_estimate_indices': rejected,
                    'exploration_indices': exploration,
                    'estimate_source_unit': sorted(groups), 'runtime_promotion': False,
                    'reason': 'offline shortlist only; measured selection remains mandatory',
                    'space': [{'index': i, 'plan': asdict(p), 'selected': i in chosen}
                              for i, p in enumerate(plans)]}
