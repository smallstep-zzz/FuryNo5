"""Device-scoped region-cover search. Proposes plans; never rewrites/runs a model.

Costs are a serial same-domain proxy, not an end-to-end latency prediction.
Semantic contracts are matched mechanically; asserted equivalence still needs
independent numerical, artifact and NPU-trace acceptance before execution.
"""
import argparse
from collections import Counter
import heapq
import itertools
import math
from pathlib import Path
import time

from tplmachine.io import InputError,digest,read_json,write_json

_BYTES={'bfloat16':2,'float16':2,'float32':4,'int8':1,'int32':4,'int64':8,'bool':1}


def tensor_bytes(spec):
    if spec.get('dtype') not in _BYTES or not spec.get('layout'):
        raise InputError('explicit supported dtype and layout required')
    if not isinstance(spec.get('shape'),list) or any(type(x)!=int or x<1 for x in spec['shape']):
        raise InputError('positive static tensor shape required')
    return math.prod(spec['shape'])*_BYTES[spec['dtype']]


def graph_view(graph):
    if graph.get('state')!='stateless' or graph.get('alias_policy')!='fresh_outputs' or not graph.get('precision'):
        raise InputError('explicit stateless/fresh-output/precision contract required')
    inputs=graph['inputs'];nodes=graph['nodes'];known=set(inputs);by_id={};specs=dict(inputs)
    if not nodes or len(nodes)>128 or not graph['outputs']:raise InputError('graph requires1..128 nodes and outputs')
    for spec in inputs.values():tensor_bytes(spec)
    for node in nodes:
        name=node['id']
        if name in known or any(x not in known for x in node['inputs']):raise InputError('unique topologically ordered graph required')
        if node.get('pure') is not True:raise InputError('stateful/alias-mutating graph needs a separate execution adapter')
        if not node.get('operator') or not node.get('family'):raise InputError('semantic operator and family required')
        tensor_bytes(node['output']);by_id[name]=node;specs[name]=node['output'];known.add(name)
    if any(x not in known for x in graph['outputs']):raise InputError('unknown graph output')
    live=set(graph['outputs']);stack=list(live)
    while stack:
        name=stack.pop()
        if name in by_id:
            for value in by_id[name]['inputs']:
                if value not in live:live.add(value);stack.append(value)
    # No algebraic identity, dtype change or floating-point reassociation here.
    kept=[n for n in nodes if n['id'] in live]
    consumers={name:set() for name in live}
    for node in kept:
        for value in node['inputs']:consumers[value].add(node['id'])
    return dict(graph,inputs={k:v for k,v in inputs.items() if k in live},nodes=kept),specs,consumers,[n['id'] for n in nodes if n['id'] not in live]


def region_contract(graph,specs,consumers,region):
    """Canonical topology + logical tensors; physical layouts belong to tactics."""
    region=set(region);ordered=[n for n in graph['nodes'] if n['id'] in region]
    ids={n['id']:f'n{i}' for i,n in enumerate(ordered)};external=[]
    for node in ordered:
        for value in node['inputs']:
            if value not in region and value not in external:external.append(value)
    ids.update({name:f'i{i}' for i,name in enumerate(external)})
    outputs=[n['id'] for n in ordered if n['id'] in graph['outputs'] or consumers[n['id']]-region]
    def logical(spec):return {k:v for k,v in spec.items() if k!='layout'}
    contract={'nodes':[{'operator':n['operator'],'family':n['family'],'attributes':n.get('attributes',{}),
                       'inputs':[ids[x] for x in n['inputs']],'output':logical(n['output'])} for n in ordered],
              'inputs':[logical(specs[x]) for x in external],'outputs':[ids[x] for x in outputs],
              'precision':graph.get('precision',{}),'state':'stateless','alias':'fresh_outputs'}
    return digest(contract),external,outputs,contract


def regions(graph,consumers,max_nodes=6,limit=512):
    if not 1<=max_nodes<=12 or not 1<=limit<=8192:raise InputError('bounded region enumeration required')
    names=[n['id'] for n in graph['nodes']];neighbors={n:set() for n in names}
    for node in graph['nodes']:
        for parent in node['inputs']:
            if parent in neighbors:neighbors[node['id']].add(parent);neighbors[parent].add(node['id'])
    pending=[frozenset([name]) for name in names];seen=set(pending);result=[];truncated=False
    for group in pending:
        if len(result)>=limit:truncated=True;break
        result.append(group)
        if len(group)<max_nodes:
            adjacent=set().union(*(neighbors[x] for x in group))-group
            for value in sorted(adjacent):
                nxt=group|{value}
                if nxt not in seen:
                    if len(pending)>=limit:truncated=True;continue
                    seen.add(nxt);pending.append(nxt)
    return result,truncated


def validate_book(book):
    signature=book.get('device',{})
    for key in ('architecture','target','sdk','compiler','precision_policy'):
        if not signature.get(key):raise InputError('device fingerprint missing '+key)
    if book.get('domain') not in ('official_cycles','hardware_ns'):raise InputError('one explicit cost domain required')
    if book['domain']=='hardware_ns':
        for key in ('hardware_revision','driver','runtime','measurement_protocol'):
            if not signature.get(key):raise InputError('hardware timing fingerprint missing '+key)
    seen=set()
    for row in book.get('implementations',[])+book.get('transfers',[]):
        if row.get('id') in seen:raise InputError('duplicate implementation/transfer ID')
        seen.add(row.get('id'))
        if not row.get('id') or row.get('device_sha256')!=digest(signature):raise InputError('cross-device or unscoped observation')
        if row.get('status') not in ('available','unsupported','unknown'):raise InputError('invalid capability status')
        if row['status']!='available':continue
        cost=row.get('cost');expected='official_estimator' if book['domain']=='official_cycles' else 'hardware_measurement'
        if type(cost) not in (int,float) or not math.isfinite(cost) or cost<=0 or row.get('origin')!=expected:
            raise InputError('finite positive cost and matching origin required')
        if not row.get('evidence_sha256') or not row.get('source_sha256'):raise InputError('source and cost provenance required')
        if expected=='hardware_measurement' and (row.get('numerical_passed') is not True or row.get('npu_trace_passed') is not True):
            raise InputError('hardware cost needs numerical and NPU trace admission')
        workspace=row.get('workspace_bytes')
        if workspace is not None and (type(workspace)!=int or workspace<0):raise InputError('invalid workspace budget')


def match(graph,book,max_region_nodes=6,region_limit=512):
    validate_book(book);view,specs,consumers,removed=graph_view(graph)
    proposed,truncated=regions(view,consumers,max_region_nodes,region_limit)
    index={}
    for row in book.get('implementations',[]):index.setdefault(row['semantic_key'],[]).append(row)
    found=[];gaps=[]
    for region in proposed:
        key,inputs,outputs,contract=region_contract(view,specs,consumers,region)
        for row in index.get(key,[]):
            if len(row.get('input_layouts',[]))!=len(inputs) or len(row.get('output_layouts',[]))!=len(outputs):
                raise InputError('candidate logical boundary count mismatch')
            found.append({'region':region,'inputs':inputs,'outputs':outputs,'record':row})
        if not index.get(key) and len(region)==1:
            node=next(n for n in view['nodes'] if n['id'] in region)
            gaps.append({'node':node['id'],'family':node['family'],'semantic_key':key,'status':'unobserved_not_unsupported'})
    costed=set().union(*(e['region'] for e in found if e['record']['status']=='available')) if found else set()
    return view,specs,consumers,found,{'nodes_without_costed_region':[n['id'] for n in view['nodes'] if n['id'] not in costed],
                'execution_support':'not established by static costs' if book['domain']=='official_cycles' else 'per-record only; composition still unverified',
                'dead_nodes_removed':removed,'enumerated_regions':len(proposed),
                'region_enumeration_truncated':truncated,'single_node_gaps':gaps}


def _search(graph,specs,consumers,candidates,book,*,max_states,memory_limit,baseline_only=False):
    if not 1<=max_states<=100000:raise InputError('search state budget must be1..100000')
    if memory_limit is not None and (type(memory_limit)!=int or memory_limit<1):raise InputError('positive memory limit required')
    all_nodes=frozenset(n['id'] for n in graph['nodes']);initial={k:v['layout'] for k,v in graph['inputs'].items()}
    serial=itertools.count();heap=[(0,next(serial),frozenset(),initial,[],sum(tensor_bytes(specs[k]) for k in initial),False)]
    visited={};queued={(frozenset(),tuple(sorted(initial.items()))):0};expanded=0;rejected=Counter();best=None;queue_truncated=False
    if memory_limit is not None and heap[0][5]>memory_limit:
        return {'plan':None,'expanded_states':0,'search_complete':True,'rejected':{'initial_memory_limit':1},'frontier_lower_bound':None}
    transfers={}
    for row in book.get('transfers',[]):
        key=(row['tensor_key'],row['from_layout'],row['to_layout'])
        if row['status']=='available':
            if key not in transfers or row['cost']<transfers[key]['cost']:transfers[key]=row
    while heap and expanded<max_states:
        cost,_,done,layouts,path,peak,unknown_memory=heapq.heappop(heap)
        state=(done,tuple(sorted(layouts.items())))
        if cost>=visited.get(state,float('inf')):continue
        visited[state]=cost;expanded+=1
        if done==all_nodes:
            best={'cost':cost,'steps':path,'logical_peak_estimate_bytes':peak,'workspace_unknown':unknown_memory};break
        for entry in candidates:
            row=entry['record'];group=entry['region']
            if baseline_only and not row.get('baseline'):continue
            if row['status']!='available':rejected[row['status']]+=1;continue
            if done&group or any(v not in layouts for v in entry['inputs']):continue
            if any(not graph.get('preconditions',{}).get(p,False) for p in row.get('requires',[])):
                rejected['precondition_missing']+=1;continue
            extra=0;temp=0;adapters=[];missing=False
            for value,wanted in zip(entry['inputs'],row['input_layouts']):
                actual=layouts[value]
                if actual==wanted:continue
                logical={k:v for k,v in specs[value].items() if k!='layout'}
                transfer=transfers.get((digest(logical),actual,wanted))
                if transfer is None:rejected['boundary_cost_unknown']+=1;missing=True;break
                extra+=transfer['cost'];temp+=tensor_bytes(specs[value]);adapters.append(transfer['id'])
            if missing:continue
            workspace=row.get('workspace_bytes')
            if workspace is None and memory_limit is not None:rejected['workspace_unknown']+=1;continue
            invocation_peak=sum(tensor_bytes(specs[k]) for k in layouts)+temp+sum(tensor_bytes(specs[k]) for k in entry['outputs'])+(workspace or 0)
            if memory_limit is not None and invocation_peak>memory_limit:rejected['memory_limit']+=1;continue
            nxt=done|group;live=dict(layouts)
            live.update(zip(entry['outputs'],row['output_layouts']))
            # Keep fan-out values until every remaining consumer is covered.
            live={k:v for k,v in live.items() if k in graph['outputs'] or consumers[k]-nxt}
            # Requested output layouts are real final boundaries too, never free casts.
            final_cost=0;final_temp=0
            if nxt==all_nodes:
                for value in graph['outputs']:
                    wanted=specs[value]['layout'];actual=live[value]
                    if actual!=wanted:
                        logical={k:v for k,v in specs[value].items() if k!='layout'}
                        transfer=transfers.get((digest(logical),actual,wanted))
                        if transfer is None:rejected['output_boundary_unknown']+=1;missing=True;break
                        final_cost+=transfer['cost'];final_temp+=tensor_bytes(specs[value]);adapters.append(transfer['id'])
                        live[value]=wanted
            if missing:continue
            peak_now=max(invocation_peak,sum(tensor_bytes(specs[k]) for k in live)+final_temp)
            if memory_limit is not None and peak_now>memory_limit:rejected['memory_limit']+=1;continue
            step={'implementation':row['id'],'nodes':sorted(group),'kernel_cost':row['cost'],
                  'boundary_cost':extra+final_cost,'adapters':adapters,
                  'logical_inputs':entry['inputs'],'logical_outputs':entry['outputs'],
                  'source_sha256':row['source_sha256'],'evidence_sha256':row['evidence_sha256'],
                  'binding':row.get('binding','requires executable adapter; logical inputs are not the kernel ABI')}
            new_cost=cost+row['cost']+extra+final_cost;key=(nxt,tuple(sorted(live.items())))
            if new_cost>=queued.get(key,float('inf')):continue
            if len(heap)>=max_states*4:queue_truncated=True;continue
            queued[key]=new_cost
            heapq.heappush(heap,(new_cost,next(serial),nxt,live,path+[step],max(peak,peak_now),unknown_memory or workspace is None))
    exhausted=(best is not None or not heap) and not queue_truncated
    return {'plan':best,'expanded_states':expanded,'search_complete':exhausted,'rejected':dict(rejected),
            'frontier_lower_bound':best['cost'] if best else (heap[0][0] if heap else None)}


def plan(graph,book,*,max_states=5000,max_region_nodes=6,region_limit=512,memory_limit=None):
    begin=time.perf_counter();view,specs,consumers,candidates,audit=match(graph,book,max_region_nodes,region_limit)
    if graph.get('device_sha256')!=digest(book['device']):raise InputError('graph target differs from cost book')
    baseline=_search(view,specs,consumers,candidates,book,max_states=max_states,memory_limit=memory_limit,baseline_only=True)
    selected=_search(view,specs,consumers,candidates,book,max_states=max_states,memory_limit=memory_limit)
    result={'status':'proposed' if selected['plan'] else 'needs_evidence','device':book['device'],'domain':book['domain'],
            'graph_sha256':digest(graph),'book_sha256':digest(book),
            'cost_unit':'cycles' if book['domain']=='official_cycles' else 'ns',
            'baseline':baseline,'selected':selected,'audit':audit,'matched_implementations':len(candidates),
            'family_counts':dict(Counter(n['family'] for n in view['nodes'])),
            'search_wall_s':time.perf_counter()-begin,'runtime_promotion':False,
            'numerical_validation':'required for composed/replacement graph',
            'cost_scope':'serial region+explicit boundary proxy; not overlap, wall latency or hardware ceiling',
            'memory_scope':'logical live tensors and declared workspace estimate; not allocator/physical HBM proof',
            'scope_optimal':bool(selected['plan']) and selected['search_complete'] and not audit['region_enumeration_truncated'],
            'next_gate':'compile only changed regions; independent oracle + NPU trace + fresh whole-graph comparison'}
    if selected['plan'] and baseline['plan'] and selected['plan']['cost']>0 and baseline['plan']['cost']>0:
        result['registered_space_cost_reduction']=1-selected['plan']['cost']/baseline['plan']['cost']
        result['registered_space_speedup']=baseline['plan']['cost']/selected['plan']['cost']
    result['proposal_sha256']=digest({'graph':digest(graph),'device':digest(book['device']),'domain':book['domain'],'book':digest(book),
                                       'steps':selected['plan']['steps'] if selected['plan'] else None})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--graph',required=True);parser.add_argument('--book',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--max-states',type=int,default=5000);parser.add_argument('--max-region-nodes',type=int,default=6)
    parser.add_argument('--memory-limit',type=int);a=parser.parse_args()
    if Path(a.output).exists():parser.error('preserve existing report')
    result=plan(read_json(a.graph),read_json(a.book),max_states=a.max_states,max_region_nodes=a.max_region_nodes,memory_limit=a.memory_limit)
    write_json(a.output,result)
    print({**{k:result[k] for k in ('status','domain','cost_unit','search_wall_s','scope_optimal','runtime_promotion','proposal_sha256')},
           'cost_reduction':result.get('registered_space_cost_reduction'),
           'uncosted_nodes':len(result['audit']['nodes_without_costed_region']),
           'dead_nodes_removed':len(result['audit']['dead_nodes_removed']),
           'report':str(Path(a.output).resolve())})
    return 0 if result['status']=='proposed' else 2

if __name__=='__main__':raise SystemExit(main())
