"""Advisory, cost-aware racing; predictions are ordering hints, never evidence.

``race(candidates, incumbent, context, evaluate, budget_s=...)`` calls
``evaluate(stage, candidate, state, remaining_s)``. Receipts are JSON dictionaries
with status passed/failed/pending and optional cost_s (including retries/startup).
Stages: legality, estimate, compile, gate, measure. Estimate may give
predicted_gain and expected_cost_s. Measure returns NEW paired_ns rows
[incumbent_ns, candidate_ns], up to state['requested_pairs']; alternate ordering
and synchronize inside the callback. Gate/measure must echo state['key']; measure
also echoes state['incumbent']['key'] as incumbent_key. Both must attest
evidence_kind='fresh_hardware'; gate additionally numerical_ok/npu_verified=True.

The caller supplies a previously verified incumbent with candidate/key/gate.
Context must include complete contract (ABI/input binding/weights included) and
environment (device/SDK/compiler/protocol), and candidate['source'] must identify
the complete implementation/dependency closure. All supplied fields are hashed;
no nearby-key or artifact-hash alias reuse is supported. Only exact legality,
estimate and compile receipts are cached; gate and timing evidence is fresh.
Callbacks must enforce remaining_s themselves (e.g. in a bounded subprocess).
"""
import copy
import hashlib
import json
import math
import statistics
import time


def exact_key(context, candidate):
    if not context.get('contract') or not context.get('environment'):
        raise ValueError('complete contract and environment are required')
    if not all(candidate.get(k) for k in ('id', 'mechanism', 'source')):
        raise ValueError('candidate needs id, mechanism and complete source identity')
    raw = json.dumps([context, candidate], sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _verified(gate, key):
    return (gate.get('status') == 'passed' and gate.get('key') == key
            and gate.get('evidence_kind') == 'fresh_hardware'
            and gate.get('numerical_ok') is True and gate.get('npu_verified') is True)


def _interval(pairs):
    logs = [math.log(b) - math.log(a) for a, b in pairs]
    mean = statistics.fmean(logs)
    # A conservative screening heuristic, not a calibrated confidence guarantee.
    radius = max(.005, 4 * statistics.stdev(logs) / math.sqrt(len(logs)))
    return math.exp(max(-700, mean - radius)), math.exp(min(700, mean + radius))


def race(candidates, incumbent, context, evaluate, *, budget_s, cache=None,
         min_gain=.02, pair_budgets=(4, 12, 30), exploration_fraction=.25):
    """Return JSON receipts and an advisory winner; never change serving state.

    Inadequate/uncertain evidence stays pending. Only explicit illegality,
    numerical/CPU-route proof, or adequate paired evidence rejects a candidate.
    The verified incumbent is fixed throughout a race, including every pair.
    """
    if (not math.isfinite(budget_s) or budget_s < 0 or not 0 < min_gain < 1
            or not 0 <= exploration_fraction < 1 or not pair_budgets
            or any(type(n) is not int or n < 2 for n in pair_budgets)
            or tuple(sorted(set(pair_budgets))) != tuple(pair_budgets)):
        raise ValueError('invalid race budget or screening policy')
    incumbent = copy.deepcopy(incumbent)
    base_key = exact_key(context, incumbent['candidate'])
    if incumbent.get('key') != base_key or not _verified(incumbent.get('gate', {}), base_key):
        raise ValueError('incumbent must be hardware verified for this exact scope')
    cache = {} if cache is None else cache
    spent = 0.0
    hits = 0
    records = []
    seen_keys = set()

    def call(stage, record, allowance):
        nonlocal spent, hits
        key = record['key']
        stages = cache.setdefault(key, {'key': key, 'stages': {}})
        if stages.get('key') != key:
            raise ValueError('cache identity mismatch')
        cached = stages['stages'].get(stage)
        if stage in ('legality', 'estimate', 'compile') and cached is not None:
            hits += 1
            return dict(copy.deepcopy(cached), charged_s=0, cache_hit=True)
        allowance = min(allowance, budget_s - spent)
        if allowance <= 0:
            return {'status': 'pending', 'reason': 'budget_exhausted'}
        state = {k: copy.deepcopy(v) for k, v in record.items() if k != 'candidate'}
        state['incumbent'] = copy.deepcopy(incumbent)
        started = time.monotonic()
        try:
            receipt = evaluate(stage, copy.deepcopy(record['candidate']), state, allowance)
            json.dumps(receipt, allow_nan=False)
            if not isinstance(receipt, dict) or receipt.get('status') not in ('passed', 'failed', 'pending'):
                raise ValueError('invalid callback status')
            cost = receipt.get('cost_s', 0)
            if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
                raise ValueError('invalid callback cost')
        except Exception as exc:
            receipt = {'status': 'pending', 'reason': type(exc).__name__ + ': ' + str(exc)[:200]}
            cost = 0
        charged = max(time.monotonic() - started, cost)
        spent += charged
        receipt = dict(receipt, charged_s=charged)
        if charged > allowance:
            receipt = dict(receipt, status='pending', reason='callback_exceeded_budget')
        if stage in ('legality', 'estimate', 'compile') and (receipt['status'] == 'passed' or (receipt['status']=='failed' and receipt.get('kind')=='unsupported' and (stage=='legality' or receipt.get('deterministic') is True))):
            stages['stages'][stage] = copy.deepcopy(receipt)
        return receipt

    # Screen all candidates before spending on compilation. Cheap stages cannot
    # spend the reserve intended for a different mechanism.
    reserve = budget_s * exploration_fraction
    for candidate in candidates:
        key = exact_key(context, candidate)
        if key in seen_keys or key == base_key:
            continue
        seen_keys.add(key)
        record = {'candidate': copy.deepcopy(candidate), 'key': key, 'status': 'pending',
                  'reason': 'not_evaluated', 'stages': {}, 'paired_ns': []}
        records.append(record)
        legal = call('legality', record, budget_s - spent - reserve)
        record['stages']['legality'] = legal
        if legal['status'] == 'failed' and legal.get('kind') == 'unsupported':
            record.update(status='rejected', reason='illegal')
        elif legal['status'] == 'passed':
            record['stages']['estimate'] = call('estimate', record, budget_s - spent - reserve)
        else:
            record['reason'] = legal.get('reason', 'legality_pending')

    def priority(record):
        estimate = record['stages'].get('estimate', {})
        gain, cost = estimate.get('predicted_gain', 0), estimate.get('expected_cost_s', 1)
        if (type(gain) not in (int, float) or type(cost) not in (int, float)
                or not math.isfinite(gain) or not math.isfinite(cost) or cost <= 0):
            return 0
        return gain / cost

    active = sorted((r for r in records if r['status'] == 'pending'), key=priority, reverse=True)
    exploration = next((r for r in active
                        if r['candidate']['mechanism'] != incumbent['candidate']['mechanism']), None)
    order = [r for r in active if r is not exploration] + ([exploration] if exploration else [])
    if exploration is None:
        reserve = 0
    for record in order:
        if record is exploration:
            reserve = 0
        available = lambda: max(0, budget_s - spent - reserve)
        legal = record['stages']['legality']
        if legal['status'] != 'passed':
            legal = call('legality', record, available())
            record['stages']['legality'] = legal
            if legal['status'] == 'failed' and legal.get('kind') == 'unsupported':
                record.update(status='rejected', reason='illegal')
            if legal['status'] != 'passed':
                continue
        expected = record['stages'].get('estimate', {}).get('expected_cost_s', 0)
        if record is not exploration and type(expected) in (int, float) and expected > available():
            record['reason'] = 'estimated_cost_deferred'
            continue
        compiled = call('compile', record, available())
        record['stages']['compile'] = compiled
        if compiled['status'] != 'passed':
            record['reason'] = compiled.get('reason', 'compile_pending')
            if compiled.get('kind')=='unsupported':record.update(status='rejected',reason='known_unsupported')
            continue
        gate = call('gate', record, available())
        record['stages']['gate'] = gate
        if (gate['status'] == 'failed' and gate.get('key') == record['key']
                and gate.get('kind') in ('numerical', 'cpu_route')):
            record.update(status='rejected', reason='verification_failed')
            continue
        if not _verified(gate, record['key']):
            record['reason'] = 'fresh_hardware_gate_required'
            continue
        for target in pair_budgets:
            record['requested_pairs'] = target - len(record['paired_ns'])
            measured = call('measure', record, available())
            record['stages']['measure'] = measured
            rows = measured.get('paired_ns', [])
            valid = (measured['status'] == 'passed' and measured.get('key') == record['key']
                     and measured.get('incumbent_key') == base_key
                     and measured.get('evidence_kind') == 'fresh_hardware'
                     and isinstance(rows, list) and 0 < len(rows) <= record['requested_pairs'])
            if valid:
                valid = all(isinstance(p, (list, tuple)) and len(p) == 2
                            and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in p)
                            for p in rows)
            if not valid:
                record['reason'] = 'fresh_paired_hardware_samples_required'
                break
            record['paired_ns'].extend(rows)
            record['reason'] = 'insufficient_or_uncertain_pairs'
            if len(record['paired_ns']) < 12:
                continue
            lower, upper = _interval(record['paired_ns'])
            record.update(lower_ratio_heuristic=lower, upper_ratio_heuristic=upper)
            if upper < 1 - min_gain:
                record.update(status='qualified', reason='paired_minimum_gain_screen_passed')
                break
            if lower >= 1 - min_gain:
                record.update(status='rejected', reason='paired_minimum_gain_screen_failed')
                break
    qualified = [r for r in records if r['status'] == 'qualified']
    winner = incumbent
    if qualified:
        best = min(qualified, key=lambda r: r['upper_ratio_heuristic'])
        best['status'] = 'winner'
        winner = {'candidate': best['candidate'], 'key': best['key'],
                  'gate': best['stages']['gate'], 'compile': best['stages']['compile']}
    return {'schema': 'tclmachine.adaptive-race.v1', 'incumbent': incumbent,
            'winner': winner, 'candidates': records, 'spent_s': spent, 'budget_s': budget_s,
            'cache_hits': hits, 'cache': cache, 'runtime_promotion': False,
            'screen_scope': 'heuristic advisory screen; no calibrated confidence guarantee'}
