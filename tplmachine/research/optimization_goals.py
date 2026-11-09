"""Objective-specific adoption: mandatory correctness, bounded costs, explicit gains."""
from ..io import read_json,file_digest
from pathlib import Path


def decide(row,stability_verified=False):
    steps=row.get('steps',{});fixed=steps.get('fixed',{}).get('wall_s');cached=steps.get('cached',{}).get('wall_s')
    safe=row.get('fresh_gates') is True and row.get('selection_quality') is True
    ratio=row.get('worst_selected_ratio')
    if not isinstance(ratio,(int,float)) or not 0<ratio<=1.03:safe=False
    completed=bool(steps) and all(s.get('returncode')==0 for s in steps.values())
    search=bool(fixed and cached and cached<fixed*.8)
    stable=bool(stability_verified and fixed and cached and cached<=fixed*1.10)
    # No claim of a new inference gain when the same executable remains selected.
    goals={'optimization_turnaround':search,'failure_containment':stable,
           'new_inference_speedup':row.get('new_inference_speedup_verified') is True}
    return {'eligible':bool(safe and completed and any(goals.values())), 'goals_met':goals,
            'mandatory_gates':safe,'stability_verified':bool(stability_verified),
            'limits':{'selection_slowdown_max':.03,'stability_turnaround_tax_max':.10}}


def safety_verified(path):
    try:
        r=read_json(path);source=Path(__file__).with_name('fault_domains.py')
        return r.get('parent_death_worker_exit') is True and r.get('candidate_crash_timeout_isolation') is True and r.get('source_sha256')==file_digest(source)
    except (OSError,ValueError,TypeError):return False
