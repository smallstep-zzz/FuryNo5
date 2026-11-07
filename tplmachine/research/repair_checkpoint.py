"""Bounded representative regressions; existing collection evidence is never overwritten."""
import argparse
from dataclasses import asdict
from pathlib import Path
from ..io import read_json, write_json, digest


def run(root, output, per_cause=2, causes=None):
    import torch
    from .checkpoint_training import failure_key
    from .rules import SchedulePlan, propose
    from .fixtures import load_fixture
    from .pipeline import run_queries
    from .collection_policy import POLICY
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts, seen, selected, excluded = {}, set(), [], []
    plans = {}
    for path in sorted((root/'dataset/measurements').glob('*/prepared/*/failure.json')):
        failure = read_json(path)
        job_path = path.with_name('job.json')
        if not job_path.exists():
            continue
        job = read_json(job_path)
        cause = failure_key(failure)
        family = job['workload']['contract']['family']
        if cause == 'compile_or_CPU_oracle' and family in ('layer_norm','batch_norm'):
            cause = 'normalization_import_or_capture'
        if cause not in (causes or ('addmm_import','trace_missing','numerical_mismatch','normalization_import_or_capture','normalization_axis_capture')) or counts.get(cause,0)>=per_cause:
            continue
        workload = dict(job['workload'])
        workload['contract'] = read_json(job_path)['workload']['contract']
        contract = workload['contract']
        signature = (cause, family, digest(contract['inputs']))
        if signature in seen:
            continue
        seen.add(signature)
        if family == 'layer_norm' and contract['inputs'][0]['shape'][-len(contract['attributes']['normalized_shape']):] != contract['attributes']['normalized_shape']:
            # Migrate only when the retained true output proves the channel-axis interpretation.
            data = load_fixture(workload['fixture'])
            args = data['args']; attrs = contract['attributes']
            if len(attrs['normalized_shape'])!=1 or args[0].shape[1]!=attrs['normalized_shape'][0]:
                excluded.append({'path':str(path),'reason':'normalization axes not proven'});continue
            ref = torch.nn.functional.layer_norm(args[0].movedim(1,-1),attrs['normalized_shape'],
                args[1] if attrs['affine'] else None,args[2] if attrs['affine'] else None,attrs['eps']).movedim(-1,1)
            if not torch.equal(ref,data['reference']):
                excluded.append({'path':str(path),'reason':'channel-axis reference does not match'});continue
            attrs.update(channel_axis=1,normalized_axes=[1])
            workload['query_id'] = digest(contract)
        plan = job['plan']
        if plan not in [asdict(p) for p in propose(contract)]:
            excluded.append({'path':str(path),'reason':'invalid semantics plan removed'});continue
        if workload['query_id'] in plans:
            continue
        workload['repair_origin'] = {'cause':cause,'original_job':str(job_path),'old_failure':str(path)}
        selected.append(workload)
        plans[workload['query_id']] = [plan]
        counts[cause] = counts.get(cause,0)+1
    write_json(output/'selection.json', {'counts':counts,'selected':selected,'excluded':excluded,
        'policy':'root cause first, distinct family/shape/dtype representatives; no LLM calls'})
    config={'candidate_plans':plans,'candidates_per_query':1,'max_measurements':len(selected),
        'prepared_queue_jobs':len(selected),'device_batch_jobs':1,'prepared_queue_bytes':512*1024**2,
        'window_budget_s':3600,'measurement_policy':POLICY,
        'model_roots':{r['model']:str(output/'models'/r['model'].replace('/','--')) for r in selected}}
    accepted, failed=run_queries(selected,output/'queue',config,phase='checkpoint-repair')
    result={'accepted':len(accepted),'failed':len(failed), 'selected':len(selected),
        'npu_tasks':sum(r['npu_tasks'] for r in accepted),'cpu_routes':sum(r['cpu_routes'] for r in accepted),
        'unknown_graphs':sum(r['unknown_graphs'] for r in accepted),
        'accepted_candidates':[{'model':r['model'],'candidate_id':r['candidate_id'],'duration_ns':r['duration_ns']} for r in accepted],
        'failures':failed,'original_evidence_preserved':True,'training_labels_mixed_with_previous_scope':False}
    write_json(output/'repair_result.json',result)
    return result


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root');p.add_argument('output');p.add_argument('--per-cause',type=int,default=2)
    p.add_argument('--causes',nargs='+',help='retest only these grouped causes')
    a=p.parse_args()
    result=run(a.root,a.output,a.per_cause,a.causes)
    print(json.dumps({k:v for k,v in result.items() if k not in ('failures','accepted_candidates')}))
