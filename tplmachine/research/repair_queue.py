"""Deduplicate every preflight cause into an ordered, resumable repair ledger."""
import argparse
import re
from pathlib import Path
from ..io import read_json,write_json,digest,file_digest


def priority(op):
    if any(w in op for w in ('scatter','copy.default')):return 8
    for i,words in enumerate((('binding','assert_tensor_metadata'),('arange',),
        ('slice','transpose','permute','view','reshape','clone','unsqueeze','expand','select'),
        ('_to_copy','typecast','to.'),('add','mul','sub','neg','relu'),('conv',),
        ('mean','rsqrt','norm','softmax','gelu','silu'),('embedding','index'),('matmul','bmm','mm'))):
        if any(w in op for w in words):return i
    return 9


def build(campaign,coverage=None):
    from .core_aten import inference_scope
    paths=sorted(Path(campaign).glob('*/model.fxb.plan/preflight.json'))
    if len(paths)>512:raise ValueError('repair intake exceeds 512 cases')
    tasks={};incomplete=[];excluded=[];models={}
    for path in paths:
        case=path.parent.parent.name;summary=read_json(path)
        receipt=path.parent.parent/'result.json'
        identity=read_json(receipt).get('identity',{}) if receipt.exists() else {}
        model=identity.get('model_id') if isinstance(identity,dict) else None
        models[case]=model if isinstance(model,str) and model else 'fixture:'+case
        if summary.get('status')!='blocked':continue
        all_groups=path.parent/'failure-groups.json'
        if all_groups.exists():groups=read_json(all_groups)
        elif 'failure_groups' in summary:
            groups=summary['failure_groups']
            if len(groups)<summary.get('distinct_failure_groups',len(groups)):incomplete.append(case)
        else:groups=[{'op':'binding','reason':summary.get('code','unknown')+': '+summary.get('error','')[:300],'occurrences':1}]
        for g in groups:
            op=g['op'];reason=g['reason'];category=g.get('category','unclassified_legacy')
            if inference_scope(op)=='excluded_training_only':
                excluded.append({'case':case,'operator':op,'occurrences':g.get('occurrences',1)})
                continue
            # Legacy bare KeyError messages are missing upstream tensor bindings,
            # not a new TCL implementation for every node name. Keep raw reports.
            if len(reason)>2 and reason[0]==reason[-1]=="'" and reason[1:-1].isidentifier():
                reason='upstream tensor binding unavailable';category='binding_dependency'
            # FX value names identify a location, not a different implementation.
            reason=re.sub(r'^[A-Za-z_]\w*: (explicit packing required for noncontiguous tensors)$',r'\1',reason)
            key=digest({'operator':op,'reason':reason})[:20]
            row=tasks.setdefault(key,{'id':key,'operator':op,'reason':reason,'priority':priority(op),
                'status':'needs_binding_diagnosis' if category=='binding_dependency' else 'needs_shared_rule_or_guard',
                'category':category,'occurrences':0,'cases':[]})
            row['occurrences']+=g.get('occurrences',1)
            row['cases'].append({'case':case,'preflight':str(path),'sha256':file_digest(path),
                'representative_node':g.get('node'),'observed_reason':g['reason'],
                'occurrences':g.get('occurrences',1)})
    breadth={}
    for task in tasks.values():
        breadth.setdefault(task['operator'],set()).update(models[c['case']] for c in task['cases'])
    for task in tasks.values():task['observed_model_count']=len(breadth[task['operator']])
    ordered=sorted(tasks.values(),key=lambda x:(x['category']=='binding_dependency',-x['observed_model_count'],-x['occurrences'],x['priority'],x['id']))
    ordering='observed model breadth, then direct frequency, then ease; model_id deduplicated, fixture IDs used when provenance is absent; not a performance estimate'
    if coverage is not None:
        profile=read_json(coverage)
        if profile.get('schema')!='tclmachine.core-aten-coverage.v1':raise ValueError('unknown coverage schema')
        ranks={r['operator']:i for i,r in enumerate(profile['priority'])}
        ordered.sort(key=lambda r:(r['category']=='binding_dependency',ranks.get(r['operator'],len(ranks)),r['priority'],-r['occurrences'],r['id']))
        ordering='Core ATen corpus: blocked-model breadth then direct frequency; dependencies separate; ease breaks ties'
    return {'schema':'tclmachine.repair-queue.v1','campaign':str(Path(campaign).absolute()),
        'case_count':len(paths),'root_cause_count':len(tasks),'incomplete_group_cases':incomplete,
        'excluded_training_groups':excluded,
        'coverage_sha256':file_digest(coverage) if coverage is not None else None,
        'cause_status':'operator/reason groups are triage hypotheses, not proven independent root causes',
        'ordering':ordering,
        'gate':'source/SDK/shape-specific numerical and NPU evidence still required; no model marked supported',
        'tasks':ordered}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=3)
    p.add_argument('--coverage',type=Path,help='Core ATen coverage.json; rank shared repairs by observed model frequency')
    a=p.parse_args()
    if not 1<=a.limit<=20:p.error('limit must be1..20')
    result=build(a.campaign,a.coverage);write_json(a.out,result)
    import json
    print(json.dumps({k:result[k] for k in ('case_count','root_cause_count','incomplete_group_cases')}|
        {'next':[{k:r[k] for k in ('id','operator','reason','priority','occurrences')} for r in result['tasks'][:a.limit]],'ledger':str(a.out)}))


if __name__=='__main__':main()
