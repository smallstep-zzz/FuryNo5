"""Pinned Core ATen coverage and observed-model repair priorities; no device work."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from ..io import digest, file_digest, read_json, write_json

DOC_URL = 'https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_ir.html'


def inference_scope(operator):
    parts = operator.split('.')
    name = parts[1] if len(parts) > 1 else operator
    if 'backward' in name or name.startswith(('_fused_adam', '_fused_sgd')):
        return 'excluded_training_only'
    if 'batch_norm' in name or 'dropout' in name:
        return 'conditional_inference'
    return 'inference'


def snapshot(*, include_noncore=False):
    import torch
    from importlib.metadata import version, PackageNotFoundError
    try:sdk = version('furiosa-torch')
    except PackageNotFoundError:sdk = None
    # Diagnostic registry enumeration, not an execution/dispatch replacement.
    packets = sorted({n[6:].split('.', 1)[0] for n in torch._C._dispatch_get_all_op_names()
                      if n.startswith('aten::')})
    rows = []
    for name in packets:
        packet = getattr(torch.ops.aten, name)
        for overload in packet.overloads():
            op = getattr(packet, overload)
            core = torch.Tag.core in op.tags
            if core or include_noncore:
                row = {'operator': str(op), 'schema': str(op._schema),
                       'scope': inference_scope(str(op))}
                if include_noncore:
                    row['core'] = core
                    if not core and row['scope'] != 'excluded_training_only':
                        row['scope'] = 'noncore_not_classified'
                rows.append(row)
    rows.sort(key=lambda r: r['operator'])
    return {'schema': 'tclmachine.aten-registry.v1' if include_noncore else 'tclmachine.core-aten-baseline.v1',
            'torch_version': torch.__version__,
            'source': 'installed ATen dispatcher' if include_noncore else 'installed ATen overload tags: torch.Tag.core',
            'documentation': DOC_URL,
            'furiosa_torch_version': sdk,
            'operator_count': len(rows), 'packet_count': len({r['operator'].rsplit('.', 1)[0] for r in rows}),
            'scope_counts': dict(Counter(r['scope'] for r in rows)),
            'operators_sha256': digest(rows), 'operators': rows}


def _qualified_evidence(path, sdk=None):
    """Evidence is per captured subgraph/signature, never universal op support."""
    if path is None:
        return {}, []
    summary = read_json(path)
    if sdk is not None and summary.get('sdk') != sdk:
        return {}, [{'reason': 'evidence SDK differs from the baseline', 'sdk': summary.get('sdk')}]
    by_op = defaultdict(dict)
    skipped = []
    for case in summary['cases']:
        coverage = case.get('coverage', {})
        trace = (case.get('npu_task_events', 0) > 0 or
                 (coverage.get('expected_compute_graphs', 0) > 0 and
                  coverage.get('unknown_graphs') == 0 and
                  coverage.get('expected_compute_graphs') == coverage.get('npu_confirmed_graphs')))
        if case.get('status') != 'passed' or case.get('repeats', 0) < 2 or not trace or 'tolerance' not in case:
            skipped.append({'case': case.get('case'), 'reason': 'numerical/repeated/NPU gate missing'})
            continue
        root = Path(case['evidence_root'])
        candidates = {root / case['case'] / 'model.fxb.plan/operator-inventory.json'}
        if case.get('group'):
            candidates.add(root / case['group'] / case['case'] / 'model.fxb.plan/operator-inventory.json')
        available = [p for p in candidates if p.is_file()]
        if len(available) != 1:
            skipped.append({'case': case['case'], 'reason': 'signature inventory unavailable or ambiguous'})
            continue
        inventory = available[0];inventory_hash = file_digest(inventory)
        for row in read_json(inventory)['nodes']:
            # Legacy feature inventories do not record every scalar attribute.
            # Keep a case-level qualification instead of inventing exact ABI equivalence.
            key = digest({'case': case['case'], 'inventory_sha256': inventory_hash,
                          'operator': row['operator']})
            by_op[row['operator']][key] = {
                'qualification_sha256': key, 'inputs': row.get('inputs', []), 'output': row.get('output'),
                'case': case['case'], 'inventory': str(inventory), 'inventory_sha256': inventory_hash,
                'scope': 'captured_subgraph_numerical_and_NPU_evidence; tested_inputs_only',
                'sdk': summary.get('sdk'), 'server': summary.get('server')}
    return {op: list(rows.values()) for op, rows in by_op.items()}, skipped


def report(baseline_path, campaigns, *, evidence=None, exclude_cases=()):
    baseline = read_json(baseline_path)
    if baseline.get('schema') != 'tclmachine.core-aten-baseline.v1':
        raise ValueError('unknown Core ATen baseline schema')
    baseline_rows = {r['operator']: r for r in baseline['operators']}
    if len(baseline_rows) != len(baseline['operators']) or digest(baseline['operators']) != baseline['operators_sha256']:
        raise ValueError('duplicate or modified Core ATen baseline')
    # Take max occurrences per model across shapes/revisions. Repeated exports
    # cannot outweigh breadth across independent models.
    observations = defaultdict(lambda: defaultdict(Counter))
    examples = defaultdict(dict)
    cases, seen, missing = [], set(), []
    for campaign in campaigns:
        for result_path in sorted(Path(campaign).glob('*/result.json')):
            if result_path.parent.name in exclude_cases:
                continue
            if not (result_path.parent/'model.fxb.plan/operator-inventory.json').is_file():
                result = read_json(result_path)
                missing.append({'case': result_path.parent.name, 'status': result.get('status', 'unknown'),
                                'reason': result.get('error', 'no captured operator inventory')[:500]})
        paths = sorted(Path(campaign).glob('*/model.fxb.plan/operator-inventory.json'))
        if len(paths) > 512:
            raise ValueError('cohort intake exceeds 512 cases')
        for path in paths:
            case = path.parent.parent.name
            if case in exclude_cases:
                continue
            result_path = path.parent.parent / 'result.json'
            result = read_json(result_path) if result_path.is_file() else {}
            identity = result.get('identity', {})
            model = identity.get('model_id', case)
            inventory = read_json(path)
            fingerprint = (model, file_digest(path))
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            counts = defaultdict(Counter)
            for node in inventory['nodes']:
                op = node['operator']
                counts[op]['occurrences'] += 1
                admission = node.get('admission', 'unknown')
                if admission == 'metadata_admitted':
                    counts[op]['admitted'] += 1
                elif admission == 'binding_dependency':
                    counts[op]['dependency'] += 1
                elif admission == 'rule_or_contract_gap':
                    counts[op]['blocked'] += 1
                    examples[op].setdefault(model, {k: node.get(k) for k in
                        ('node', 'inputs', 'output', 'admission_reason')})
                else:
                    counts[op]['unknown'] += 1
            for op, counts_for_op in counts.items():
                for key, value in counts_for_op.items():
                    observations[op][model][key] = max(observations[op][model][key], value)
            cases.append({'case': case, 'model': model, 'revision': identity.get('revision'),
                          'inventory': str(path), 'sha256': fingerprint[1], 'status': result.get('status', 'unknown')})
    evidence_by_op, skipped = _qualified_evidence(evidence,baseline.get('furiosa_torch_version'))
    from ..pointwise_rules import TARGETS
    from ..reduction_rules import TARGETS as REDUCTIONS
    rows = []
    for op in sorted(set(baseline_rows) | set(observations) | set(evidence_by_op)):
        scope = baseline_rows.get(op, {}).get('scope', inference_scope(op))
        models = observations[op]
        totals = sum(models.values(), Counter())
        proof = evidence_by_op.get(op, [])
        if scope == 'excluded_training_only':
            status = 'excluded_training_only'
        elif proof and totals['blocked']:
            status = 'partial_feature_verified'
        elif proof:
            status = 'feature_verified_with_limits'
        elif totals['admitted'] and totals['blocked']:
            status = 'partial_metadata_admission'
        elif totals['admitted']:
            status = 'metadata_admitted_only'
        elif totals['blocked']:
            status = 'rule_or_contract_gap'
        else:
            status = 'unknown'
        rows.append({'operator': op, 'core': op in baseline_rows, 'scope': scope, 'status': status,
                     'registered_generator': 'pointwise' if op in TARGETS else 'axis_reduction' if op in REDUCTIONS else None,
                     'observed_models': len(models), 'occurrences': totals['occurrences'],
                     'blocked_models': sum(c['blocked'] > 0 for c in models.values()),
                     'blocking_occurrences': totals['blocked'], 'binding_dependency_occurrences': totals['dependency'],
                     'metadata_admitted_occurrences': totals['admitted'], 'unknown_admission_occurrences': totals['unknown'],
                     'npu_feature_cases': len(proof), 'evidence': proof,
                     'first_blocker': next(iter(examples[op].values()), None),
                     'hardware_support': 'not_established_for_all_signatures'})
    core_rows = [r for r in rows if r['core']]
    backlog = sorted((r for r in rows if r['scope'] != 'excluded_training_only' and r['blocked_models']),
                     key=lambda r: (-r['blocked_models'], -r['blocking_occurrences'], -r['observed_models'], -r['occurrences'], r['operator']))
    return {'schema': 'tclmachine.core-aten-coverage.v1',
            'baseline': {k: v for k, v in baseline.items() if k != 'operators'},
            'baseline_file_sha256': file_digest(baseline_path),
            'summary': {'core_overloads': len(core_rows),
                        'inference_core_overloads': sum(r['scope'] != 'excluded_training_only' for r in core_rows),
                        'core_status_counts': dict(Counter(r['status'] for r in core_rows)),
                        'observed_models': len({r['model'] for r in cases}), 'captured_cases': len(cases),
                        'noncore_observed_operators': sum(not r['core'] and r['observed_models'] > 0 for r in rows),
                        'direct_blocker_operators': len(backlog), 'cases_without_inventory': len(missing)},
            'policy': {'ranking': 'blocked model breadth, direct blocker frequency, model breadth, occurrence frequency',
                       'frequency': 'sum of max count per model across captured shapes/revisions; not execution time',
                       'evidence': 'tested subgraph signatures only; no universal NPU support or model success claim',
                       'noncore': 'retain high-level operators; do not force decomposition just to match denominator',
                       'scope': 'backward/optimizer excluded; mixed training/inference APIs require inference attributes'},
            'cases': cases, 'cases_without_inventory': missing,
            'excluded_cases': list(exclude_cases), 'skipped_evidence': skipped,
            'operators': rows, 'priority': [{k: r[k] for k in
                ('operator', 'core', 'blocked_models', 'blocking_occurrences', 'observed_models', 'occurrences', 'status', 'first_blocker')}
                for r in backlog]}


def markdown(value):
    s = value['summary']
    lines = ['# Core ATen inference support ledger', '',
             f"Baseline: Torch {value['baseline']['torch_version']}; {s['core_overloads']} core overloads, "
             f"{s['inference_core_overloads']} in inference scope. Corpus: {s['observed_models']} models.", '',
             'Counts are metadata/feature evidence, not universal operator support. Unknown is not unsupported hardware.', '',
             '## Repair order', '', '| Operator | Blocked models | Direct nodes | All models | Occurrences |',
             '|---|---:|---:|---:|---:|']
    lines += [f"| `{r['operator']}` | {r['blocked_models']} | {r['blocking_occurrences']} | {r['observed_models']} | {r['occurrences']} |"
              for r in value['priority']]
    lines += ['', '## Pinned Core ATen ledger', '',
              '| Operator | Scope | Status | Models | Direct gaps | NPU feature cases |', '|---|---|---|---:|---:|---:|']
    lines += [f"| `{r['operator']}` | {r['scope']} | {r['status']} | {r['observed_models']} | {r['blocking_occurrences']} | {r['npu_feature_cases']} |"
              for r in value['operators'] if r['core']]
    lines += ['', '## Observed operators outside the core baseline', '',
              '| Operator | Status | Models | Direct gaps |', '|---|---|---:|---:|']
    lines += [f"| `{r['operator']}` | {r['status']} | {r['observed_models']} | {r['blocking_occurrences']} |"
              for r in value['operators'] if not r['core'] and r['observed_models']]
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    snap = sub.add_parser('snapshot', help='read installed Torch core tags; no NPU or model loading')
    snap.add_argument('--out', type=Path, required=True)
    snap.add_argument('--all', action='store_true', help='inventory the whole ATen registry without testing it')
    check = sub.add_parser('probe', help='run bounded CPU samples and execution-plan preflight')
    check.add_argument('--out', type=Path, required=True)
    check.add_argument('--all', action='store_true', help='include non-Core dispatcher operators')
    check.add_argument('--operator', action='append', default=[], help='test an exact overload; repeat as needed')
    check.add_argument('--dtype', choices=('float32', 'bfloat16', 'int64', 'bool'), action='append')
    check.add_argument('--cases-per-dtype', type=int, choices=range(1, 5), default=1)
    check.add_argument('--output-layout', choices=('preserve', 'contiguous'), default='preserve')
    check.add_argument('--require-admitted', action='store_true',
                       help='fail if an eligible overload lacks admission or a tested case fails')
    prioritize = sub.add_parser('triage', help='group probe blockers by shared rules and rank by observed model frequency')
    prioritize.add_argument('--probe', type=Path, required=True)
    prioritize.add_argument('--coverage', type=Path, required=True)
    prioritize.add_argument('--out', type=Path, required=True)
    rep = sub.add_parser('report', help='aggregate existing model metadata and feature evidence only')
    rep.add_argument('--baseline', type=Path, required=True)
    rep.add_argument('--campaign', type=Path, action='append', required=True)
    rep.add_argument('--evidence', type=Path)
    rep.add_argument('--exclude-case', action='append', default=[])
    rep.add_argument('--out', type=Path, required=True)
    rep.add_argument('--limit', type=int, default=10)
    a = p.parse_args()
    import json
    if a.command == 'snapshot':
        value = snapshot(include_noncore=a.all);write_json(a.out, value)
        print(json.dumps({k: v for k, v in value.items() if k != 'operators'}));return
    if a.command == 'probe':
        from .core_aten_probe import probe, write_reports
        if a.out.exists():
            p.error('--out must be a new directory')
        try:
            value = probe(snapshot(include_noncore=a.all),
                          dtypes=tuple(dict.fromkeys(a.dtype or ('float32', 'bfloat16', 'int64', 'bool'))),
                          trials=a.cases_per_dtype, selected=a.operator, output_layout=a.output_layout)
        except (ValueError, ImportError, RuntimeError) as exc:
            p.error(str(exc))
        write_reports(a.out, value)
        print(json.dumps({k: v for k, v in value.items() if k != 'operators'} | {'reports': str(a.out)}))
        if a.require_admitted and any(row['status'] not in
                ('metadata_admitted', 'excluded_training_only', 'requires_training_attributes')
                for row in value['operators']):
            raise SystemExit(1)
        return
    if a.command == 'triage':
        from .core_aten_triage import triage, markdown as triage_markdown
        value = triage(read_json(a.probe), read_json(a.coverage))
        a.out.mkdir(parents=True, exist_ok=False)
        write_json(a.out / 'triage.json', value)
        (a.out / 'ATEN_TRIAGE.md').write_text(triage_markdown(value), encoding='utf-8')
        print(json.dumps({'blocked_overloads': value['blocked_overloads'],
                          'families': len(value['groups']), 'reports': str(a.out)}))
        return
    if not 1 <= a.limit <= 30:
        p.error('limit must be 1..30')
    a.out.mkdir(parents=True, exist_ok=False)
    value = report(a.baseline, a.campaign, evidence=a.evidence, exclude_cases=a.exclude_case)
    write_json(a.out / 'coverage.json', value)
    write_json(a.out / 'priority.json', value['priority'])
    (a.out / 'CORE_ATEN_SUPPORT.md').write_text(markdown(value))
    print(json.dumps({'summary': value['summary'], 'next': value['priority'][:a.limit], 'reports': str(a.out)}))


if __name__ == '__main__':
    main()
