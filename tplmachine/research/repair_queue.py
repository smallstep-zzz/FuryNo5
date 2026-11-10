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


def _mechanism(row):
    """Triage hypotheses only: metadata cannot establish one implementation cause."""
    reason=row.get('admission_reason','').lower();op=row.get('operator','')
    if 'packing' in reason:return 'layout_materialization'
    if 'cast requires' in reason or 'pointwise requires' in reason:return 'dtype_conversion_contract'
    if 'matmul' in reason or 'contraction' in reason:return 'contraction_dtype_rank_layout_contract'
    if 'static' in reason and 'index' in reason:return 'static_index_proof'
    if any(word in op for word in ('transpose','permute','slice','expand','view','reshape','unsqueeze','clone','alias','split','getitem')):
        return 'view_addressing_or_tuple_contract'
    return 'unclassified_contract'


def contract_families(inventory):
    """Compact shared-recipe hypotheses, independent of FX IDs and DAG roots."""
    rows=inventory.get('nodes',[])
    names={row.get('node') for row in rows}
    names.update(spec.get('name') for row in rows for spec in row.get('inputs',[]) if isinstance(spec,dict))
    ignored={'name','node','kind','user_index','source','source_pos','source_position','stack_trace','module_stack'}

    def attributes(value):
        if isinstance(value,dict):
            if 'node' in value:return 'unknown'
            return {key:attributes(item) for key,item in value.items() if key not in ignored}
        if isinstance(value,(list,tuple)):return [attributes(item) for item in value]
        return 'unknown' if value is None else value

    def tensor(spec):
        return {key:spec.get(key) if spec.get(key) is not None else 'unknown'
                for key in ('shape','dtype','stride')} if isinstance(spec,dict) else 'unknown'

    families={}
    for row in rows:
        if row.get('admission') not in ('binding_dependency','rule_or_contract_gap'):continue
        reason=row.get('admission_reason',row.get('reason','unknown'))
        prefix=re.match(r'^([A-Za-z_]\w*): (.*)$',reason)
        if prefix and prefix[1] in names:reason=prefix[2]
        if re.fullmatch(r"'[A-Za-z_]\w*'",reason):reason='upstream tensor binding unavailable'
        contract={'operator':row.get('operator','unknown'),'reason':reason,
                  'inputs':[tensor(spec) for spec in row['inputs']] if 'inputs' in row else 'unknown',
                  'output':tensor(row.get('output')),
                  'operation_attributes':attributes(row.get('attributes'))}
        family=families.setdefault(_mechanism(row),{})
        variant=family.setdefault(digest(contract),{'nodes':0,'contract':contract})
        variant['nodes']+=1
    result=[]
    for mechanism,variants in families.items():
        result.append({'mechanism':mechanism,'node_count':sum(v['nodes'] for v in variants.values()),
            'unique_signature_count':len(variants),
            'metadata_hypothesis':('Unknown mechanism; a shared recipe is not established. ' if mechanism=='unclassified_contract' else 'Candidate shared recipe. ')+
                'Missing step/layout attributes are unknown; compile signature reuse is not established.',
            'representatives':sorted(variants.values(),key=lambda v:(-v['nodes'],digest(v['contract'])))[:2]})
    return sorted(result,key=lambda family:(-family['node_count'],family['mechanism']))


def _fx_refs(value):
    if isinstance(value,dict):
        if isinstance(value.get('node'),str):yield value['node']
        else:
            for item in value.values():yield from _fx_refs(item)
    elif isinstance(value,(list,tuple)):
        for item in value:yield from _fx_refs(item)


def _dependency_graph(inventory,manifest):
    graph=inventory.get('dependency_graph')
    if graph is None and manifest is not None:
        graph=manifest.get('dependency_graph') if isinstance(manifest,dict) else None
        if graph is None:
            nodes=manifest.get('nodes',[]) if isinstance(manifest,dict) else manifest
            if isinstance(nodes,dict):nodes=[dict(row,name=name) for name,row in nodes.items()]
            graph={}
            by_name={row['node']:row for row in inventory.get('nodes',[])}
            for row in nodes:
                name=row.get('name') or row.get('node')
                if name in graph:raise ValueError('duplicate FX manifest node')
                original=by_name.get(name,{})
                if row.get('target') and original.get('operator') and row['target']!=original['operator']:
                    raise ValueError('FX manifest operator mismatch: '+str(name))
                if isinstance(row.get('value'),dict) and original.get('output'):
                    for field in ('shape','dtype'):
                        if field in row['value'] and row['value'][field]!=original['output'].get(field):
                            raise ValueError('FX manifest output metadata mismatch: '+str(name))
                graph[name]=row['argsrefs'] if 'argsrefs' in row else list(_fx_refs([row.get('args',[]),row.get('kwargs',{})]))
    if graph is None:return None
    if not isinstance(graph,dict) or any(not isinstance(name,str) or not isinstance(refs,list)
            or any(not isinstance(ref,str) for ref in refs) for name,refs in graph.items()):
        raise ValueError('dependency_graph must map node names to lists of input node names')
    return {name:set(refs) for name,refs in graph.items()}


def dependency_report(inventory,manifest=None):
    """Metadata frontier and reachability, never a count of independently fixed causes.

    An optional existing FX manifest may supply argsrefs or nested args/kwargs for inventories
    created before dependency_graph. Local rule failures remain failures downstream.
    """
    from collections import Counter,defaultdict,deque
    blocked={row['node']:row for row in inventory.get('nodes',[])
             if row.get('admission') in ('binding_dependency','rule_or_contract_gap')}
    families=contract_families(inventory)
    result={'blocked_nodes':len(blocked),'root_frontier_nodes':0,'downstream_local_gap_nodes':0,
            'propagated_binding_symptom_nodes':0,'unknown_dependency_nodes':len(blocked),
            'independent_root_cause_count':None,'frontiers':[],'mechanism_groups':[],
            'repair_families':families,'repair_family_count':len(families),
            'typed_contract_variant_count':sum(f['unique_signature_count'] for f in families),
            'policy':'DAG reachability is potential impact, not resolved nodes; downstream local contracts remain required; mechanism labels are heuristic hypotheses'}
    if any('admission' not in row for row in inventory.get('nodes',[])):
        return result|{'status':'unknown_admission','blocked_nodes':None,'unknown_dependency_nodes':None}
    try:graph=_dependency_graph(inventory,manifest)
    except (KeyError,TypeError,ValueError) as exc:
        return result|{'status':'invalid_dependency_graph','error':str(exc)[:300]}
    graph_missing=graph is None
    if graph_missing:graph={}
    users=defaultdict(list);pending={name:0 for name in graph}
    for name,refs in graph.items():
        for ref in refs:
            if ref in graph:users[ref].append(name);pending[name]+=1
    ready=deque(name for name,count in pending.items() if not count);order=[]
    while ready:
        name=ready.popleft();order.append(name)
        for user in users[name]:
            pending[user]-=1
            if not pending[user]:ready.append(user)
    if len(order)!=len(graph):return result|{'status':'invalid_dependency_graph','error':'dependency graph contains a cycle'}
    roots={};unknown={};classifications={}
    for name in order:
        refs=graph[name]
        roots[name]=set().union(*(roots[ref] for ref in refs if ref in roots))
        unknown[name]=any(ref not in graph or unknown.get(ref,False) for ref in refs)
        if name not in blocked:continue
        if unknown[name]:classifications[name]='unknown_dependency'
        elif not roots[name]:
            roots[name]={name};classifications[name]='root_frontier'
        elif blocked[name]['admission']=='binding_dependency':classifications[name]='propagated_binding_symptom'
        else:classifications[name]='downstream_local_gap'
    for name in blocked.keys()-graph.keys():classifications[name]='unknown_dependency'
    counts=Counter(classifications.values())
    for label in ('root_frontier','downstream_local_gap','propagated_binding_symptom','unknown_dependency'):
        result[label+'_nodes']=counts[label]
    frontier={name:{'node':name,'operator':blocked[name]['operator'],
                   'local_reason':blocked[name].get('admission_reason'),
                   'potentially_affected_blocked_nodes':0,'exclusive_affected_blocked_nodes':0,
                   'shared_affected_blocked_nodes':0}
              for name,kind in classifications.items() if kind=='root_frontier'}
    groups={}
    for name,row in blocked.items():
        root_set=tuple(sorted(roots.get(name,())))
        for root in root_set:
            frontier[root]['potentially_affected_blocked_nodes']+=1
            frontier[root]['exclusive_affected_blocked_nodes' if len(root_set)==1 else 'shared_affected_blocked_nodes']+=1
        key=(_mechanism(row),root_set,classifications[name])
        group=groups.setdefault(key,{'mechanism':key[0],'mechanism_evidence':'heuristic',
            'root_set':list(root_set),'dependency_class':key[2],'node_count':0,'local_contracts':Counter(),
            'representative_nodes':[]})
        group['node_count']+=1
        group['local_contracts'][(row['operator'],row.get('admission_reason',''))]+=1
        if len(group['representative_nodes'])<3:group['representative_nodes'].append(name)
    for group in groups.values():
        group['local_contracts']=[{'operator':op,'reason':reason,'nodes':count}
            for (op,reason),count in sorted(group['local_contracts'].items())]
    result.update(status='unknown_dependencies' if graph_missing else ('partial_dependencies' if any(unknown.values()) or blocked.keys()-graph.keys() else 'complete_dependencies'),
                  dependency_node_count=len(graph),dependency_edge_count=sum(map(len,graph.values())),
                  frontiers=list(frontier.values()),mechanism_groups=list(groups.values()))
    return result


def build(campaign,coverage=None,*,manifests=None):
    from .core_aten import inference_scope
    paths=sorted(Path(campaign).glob('*/model.fxb.plan/preflight.json'))
    if len(paths)>512:raise ValueError('repair intake exceeds 512 cases')
    tasks={};incomplete=[];excluded=[];models={};dependencies=[]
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
        inventory_path=path.parent/'operator-inventory.json'
        if inventory_path.exists():
            inventory=read_json(inventory_path)
            report=dependency_report(inventory,(manifests or {}).get(case))
            if report['status']=='unknown_admission':
                report['blocked_nodes']=sum(summary.get('counts',{}).values()) or sum(g.get('occurrences',1) for g in groups)
                report['unknown_dependency_nodes']=report['blocked_nodes']
                report['count_is_lower_bound']=case in incomplete
            report.update(case=case,inventory=str(inventory_path),inventory_sha256=file_digest(inventory_path))
        else:
            report={'case':case,'status':'unknown_dependencies','blocked_nodes':sum(summary.get('counts',{}).values()) or sum(g.get('occurrences',1) for g in groups),
                    'count_is_lower_bound':case in incomplete,'independent_root_cause_count':None}
            report['unknown_dependency_nodes']=report['blocked_nodes']
        dependencies.append(report)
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
        'case_count':len(paths),'root_cause_count':len(tasks),'triage_group_count':len(tasks),
        'dependency_analysis':dependencies,'incomplete_group_cases':incomplete,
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
    print(json.dumps({k:result[k] for k in ('case_count','triage_group_count','incomplete_group_cases')}|
        {'dependency_summary':[{k:r.get(k) for k in ('case','status','blocked_nodes','root_frontier_nodes',
            'downstream_local_gap_nodes','propagated_binding_symptom_nodes','unknown_dependency_nodes',
            'repair_family_count','typed_contract_variant_count')} for r in result['dependency_analysis']],
         'cause_status':result['cause_status']}|
        {'next':[{k:r[k] for k in ('id','operator','reason','priority','occurrences')} for r in result['tasks'][:a.limit]],'ledger':str(a.out)}))


if __name__=='__main__':main()
