"""Small, SDK-free repair cards and conservative review of explicit evidence.

This does not execute commands, call an LLM or certify numerical correctness.
FHA runs the named checks and retains its existing three-attempt journal.
"""
import argparse
import json
from pathlib import Path

from .compiler_registry import SEMANTIC_COMPILERS, compiler_sources
from .io import read_json

# A phase is the first failed boundary, not the last line of a model log.
PHASES = {
    'capture': ('graph_capture.py', 'capture_for_export / normalize_exported',
                ('regression', 'cpu_semantics', 'neighbors')),
    'binding': ('edf_export.py', 'bind_exported',
                ('regression', 'cpu_semantics', 'neighbors')),
    'rule': ('execution_plan.py', 'export_model admission → family build_*',
             ('regression', 'cpu_semantics', 'neighbors', 'compile_abi', 'npu')),
    'compile': ('tcl_compiler.py', 'compile_source → compile_job.compile_job',
                ('regression', 'compile_abi', 'npu')),
    'cache': ('tcl_compiler.py', 'source identity / integrity / retained recipe',
              ('regression', 'neighbors')),
    'numerical': ('verified_build.py', 'original → prepared CPU → EDF NPU',
                  ('regression', 'cpu_semantics', 'neighbors', 'compile_abi', 'npu')),
    'runtime': ('verified_worker.py', 'fresh consumer replay / trace_evidence',
                ('regression', 'compile_abi', 'npu')),
    'package': ('fxb_export/execution_fxb.py', 'export_execution_plan',
                ('regression', 'consumer_reload')),
}

# These are explicit maintainer declarations, not facts inferred from a diff.
DECLARATIONS = (
    'cause_understood', 'shared_rule_only', 'semantics_preserved',
    'acceptance_unchanged', 'integrity_preserved', 'scope_bounded',
)


def route(phase, kind=None):
    if phase not in PHASES:
        raise ValueError('Unknown phase; use: ' + ', '.join(PHASES))
    module, boundary, checks = PHASES[phase]
    result = {
        'schema': 'furyno5.repair-card.v1', 'phase': phase,
        'guide': 'docs/REPAIR_GUIDE.md#' + phase,
        'owner': 'tplmachine/' + module, 'boundary': boundary,
        'required_checks': list(checks), 'declarations': list(DECLARATIONS),
        'max_attempts': 3, 'model_hint': 'Sol 6.1 medium; no automatic model/API call',
    }
    if kind:
        entrypoint = SEMANTIC_COMPILERS.get(kind)
        result['kind'] = kind
        result['family'] = ('tplmachine/' + entrypoint[0] + '.py:' + entrypoint[1]
                            if entrypoint else None)
        # Specialized fragment/legacy routes remain explicit, never guess a new family.
        if entrypoint:
            result['compiler_sources'] = sorted('tplmachine/' + p for p in compiler_sources(kind))
        else:
            result['next_lookup'] = 'tplmachine/execution_plan.py:_compile_group / _compile_kernel'
    return result


def validate_plan(plan):
    """One bounded task, named commands, and an explicit statement of uncertainty."""
    if not isinstance(plan, dict) or plan.get('schema') != 'furyno5.repair-plan.v1':
        raise ValueError('Expected furyno5.repair-plan.v1')
    if len(json.dumps(plan, ensure_ascii=False, allow_nan=False).encode()) > 16384:
        raise ValueError('Repair plan exceeds 16 KiB; keep logs/weights as evidence paths')
    card = route(plan.get('phase'), plan.get('kind'))
    for field in ('case_id', 'hypothesis', 'action', 'contract', 'base_commit'):
        if not isinstance(plan.get(field), str) or not plan[field].strip():
            raise ValueError('Missing ' + field)
    declarations = plan.get('declarations')
    if not isinstance(declarations, dict) or set(declarations) != set(DECLARATIONS):
        raise ValueError('Record every declaration explicitly (true, false, or null)')
    if any(v is not None and type(v) is not bool for v in declarations.values()):
        raise ValueError('Declaration values must be true, false, or null')
    checks = plan.get('checks')
    if not isinstance(checks, list) or not 1 <= len(checks) <= 8:
        raise ValueError('Use 1..8 focused checks')
    names = []
    for check in checks:
        if not isinstance(check, dict):
            raise ValueError('Each check needs gate and argv')
        gate, argv = check.get('gate'), check.get('argv')
        if gate not in card['required_checks'] or gate in names:
            raise ValueError('Unknown or repeated check gate')
        if not isinstance(argv, list) or not argv or any(not isinstance(a, str) or not a for a in argv):
            raise ValueError('Use explicit argv arrays, not shell snippets')
        names.append(gate)
    if set(names) != set(card['required_checks']):
        raise ValueError('Required checks: ' + ', '.join(card['required_checks']))
    return card


def assess(plan, validation=None, *, attempt=1):
    """Exit-zero is check execution evidence only, not independent semantic proof."""
    card = validate_plan(plan)
    if type(attempt) is not int or not 1 <= attempt <= 3:
        raise ValueError('Attempt must be within the existing 1..3 journal budget')
    declarations = plan['declarations']
    reasons = [name for name, value in declarations.items() if value is False]
    unknown = [name for name, value in declarations.items() if value is None]
    expected = plan['checks']
    records = (validation or {}).get('checks', [])
    pending, failed, passed = [], [], []
    for index, check in enumerate(expected):
        row = records[index] if index < len(records) else {}
        if row.get('argv') != check['argv'] or type(row.get('returncode')) is not int:
            pending.append(check['gate'])
        elif row['returncode'] != 0 or row.get('timed_out') is True:
            failed.append(check['gate'])
        elif not row.get('log') or not Path(row['log']).is_file():
            pending.append(check['gate'])
        else:
            passed.append(check['gate'])
    if reasons:
        status = 'escalate'
    elif attempt == 3 and (failed or pending or unknown):
        status = 'escalate'
        reasons.append('attempt_budget_exhausted')
    elif failed:
        status = 'repair_failed'
    elif pending or unknown:
        status = 'needs_validation'
    else:
        status = 'ready_for_review'
    return {
        'schema': 'furyno5.repair-review.v1', 'case_id': plan['case_id'],
        'status': status, 'attempt': attempt, 'phase': card['phase'],
        'passed_checks': passed, 'failed_checks': failed, 'pending_checks': pending,
        'unconfirmed_declarations': unknown, 'escalation_reasons': reasons,
        'requested_action': ('Request a stronger reasoning model with this case history, '
                             'one contract and failing evidence; do not retry or silently loosen gates.'
                             if status == 'escalate' else 'Review evidence for this contract only.'),
        'production_approved': False,
        'scope': 'Command exits and log presence are observed; declarations require review. '
                 'No automatic NPU/full-model certification, merge or LLM escalation.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    card = commands.add_parser('route', help='Print one small repair card; no SDK needed')
    card.add_argument('phase', choices=PHASES)
    card.add_argument('--kind')
    review = commands.add_parser('assess', help='Review named check receipts without running them')
    review.add_argument('plan', type=Path)
    review.add_argument('--validation', type=Path)
    review.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.command == 'route':
        result = route(args.phase, args.kind)
    else:
        result = assess(read_json(args.plan), read_json(args.validation) if args.validation else None,
                        attempt=args.attempt)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if args.command == 'route' or result['status'] == 'ready_for_review' else 2


if __name__ == '__main__':
    raise SystemExit(main())
