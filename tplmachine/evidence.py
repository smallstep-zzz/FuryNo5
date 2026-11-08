"""Measured evidence admission, distinct from compiler estimates and expected scope."""
import math
from pathlib import Path
from .io import file_digest,digest


def candidate_rejection(record, check):
    """Only known, candidate-local failures may continue; integrity failures halt."""
    local = {'non_training_measurement_status', 'measurement_contract', 'samples',
             'cpu_routes', 'unknown_graphs', 'compiler_calls',
             'correctness_or_completion', 'coverage'}
    reasons = set(check.get('reasons', []))
    return (not check.get('accepted') and bool(reasons) and reasons <= local
            and record.get('status') in ('measured', 'unstable'))


def coverage(events,expected_invocations):
    """Conservative UID check for an exclusive single-artifact trace scope.

    UID values can be reused by different prepared programs. This function cannot
    count graph calls across multiple artifacts; isolate their trace boundaries
    instead of treating program-local UIDs as globally unique identifiers.
    """
    tasks=[e for e in events if '::Task' in e.get('name','')]
    uids={str(e.get('args',{}).get('uid')) for e in tasks if e.get('args',{}).get('uid') is not None}
    missing_uid=sum(e.get('args',{}).get('uid') is None for e in tasks)
    matched=len(uids)==expected_invocations and not missing_uid and bool(tasks)
    return {'method':'exclusive single-artifact invocation count vs SDK task uid groups',
            'expected_invocations':expected_invocations,'observed_task_uid_groups':len(uids),
            'npu_tasks':len(tasks),'unknown_graphs':0 if matched else expected_invocations,
            'uid_metadata_missing':missing_uid,'event_uids':sorted(uids),
            'per_operator_mapping':'unavailable; graph-only evidence'}


def proof_intact(record):
    try:
        root=Path(record['source_path']).parent.resolve();proof=record['proof_files']
        return bool(proof) and all((root/p).resolve().is_relative_to(root) and not (root/p).is_symlink()
            and (root/p).is_file() and file_digest(root/p)==sha for p,sha in proof.items())
    except (OSError,KeyError,TypeError,ValueError):return False


def admit(record,expected_environment,*,verify_files=True):
    reasons=[];observed=record.get('observed_environment',record.get('environment'))
    if observed!=expected_environment:reasons.append('environment_mismatch')
    if record.get('status','measured')!='measured':reasons.append('non_training_measurement_status')
    if record.get('source')!='hardware':reasons.append('not_hardware')
    contract=record.get('contract',{})
    if not (contract.get('unit')=='ns' and contract.get('clock_domain')=='host_monotonic'
            and contract.get('end_bound')=='exact' and contract.get('completion_confirmed') is True
            and contract.get('profiling_enabled') is False):reasons.append('measurement_contract')
    samples=record.get('samples_ns',[])
    if len(samples)<5 or any(type(s) not in (int,float) or not math.isfinite(s) or s<=0 for s in samples):reasons.append('samples')
    for key in ('cpu_routes','unknown_graphs','compiler_calls'):
        if type(record.get(key)) is not int or record[key]!=0:reasons.append(key)
    if record.get('numerical_passed') is not True or record.get('completion_confirmed') is not True:reasons.append('correctness_or_completion')
    cov=record.get('coverage',{})
    if not (cov.get('expected_invocations',0)>0 and cov.get('unknown_graphs')==0
            and cov.get('observed_task_uid_groups')==cov.get('expected_invocations')
            and type(record.get('npu_tasks')) is int and record['npu_tasks']>0):reasons.append('coverage')
    if verify_files and not proof_intact(record):reasons.append('proof_hash')
    return {'accepted':not reasons,'reasons':reasons,'expected_environment':expected_environment,
            'observed_environment':observed,'normalized_environment':observed if not reasons else None}
