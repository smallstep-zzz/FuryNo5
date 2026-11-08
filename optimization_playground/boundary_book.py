"""Import accepted resident two-block measurements into the experimental planner."""
import argparse
import json
from pathlib import Path
import statistics
from tplmachine.io import InputError,digest,read_json,write_json,file_digest
from .device_sweep import mlp_graph
from .device_graph import graph_view,region_contract,plan


def graph_for(shape,device,custom_tcl=False):
    a=mlp_graph(*shape,device);b=mlp_graph(*shape,device)
    names={n['id']:n['id']+'2' for n in b['nodes']}
    names.update({'x':'down','wg':'wg2','wu':'wu2','wd':'wd2'})
    a['inputs'].update({names[k]:v for k,v in b['inputs'].items() if k!='x'})
    for node in b['nodes']:
        node=dict(node,id=names[node['id']],inputs=[names[x] for x in node['inputs']])
        a['nodes'].append(node)
    a['outputs']=['down2'];a['preconditions']['custom_tcl_verified_gain']=custom_tcl
    return a


def build(result,device,source_sha,output):
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    if result['status']!='passed':raise InputError('complete accepted batch required')
    book={'device':device,'domain':'hardware_ns','implementations':[],'transfers':[]};graphs=[]
    for c in result['cases']:
        if c.get('blocks_measured')!=30 or c.get('repeats_per_block')!=256:raise InputError('unexpected measurement protocol')
        graph=graph_for(c['shape'],device,c['selected']=='tcl_joint');graphs.append(graph)
        view,specs,consumers,_=graph_view(graph)
        key,inputs,outputs,contract=region_contract(view,specs,consumers,[n['id'] for n in view['nodes']])
        for name,proof in c['proofs'].items():
            if not proof['numerical']['passed'] or not proof['numerical'].get('signal_quality',{}).get('passed'):
                raise InputError('missing meaningful numerical acceptance')
            if not proof['stages'] or any(s['cpu_routes'] or s['coverage']['unknown_graphs'] or not s['coverage']['npu_tasks'] for s in proof['stages']):
                raise InputError('incomplete NPU evidence')
            samples=c['samples_ns'][name]
            if len(samples)!=30:raise InputError('timing sample count mismatch')
            book['implementations'].append({'id':'-'.join(map(str,c['shape']))+'-'+name,
                'device_sha256':digest(device),'semantic_key':key,'contract':contract,
                'status':'available','cost':statistics.fmean(samples),'origin':'hardware_measurement',
                'source_sha256':digest({'runner':source_sha,'variant':name,'kernel':c['kernel_source_sha256']}),
                'evidence_sha256':digest({'proof':proof,'samples':samples,'fixture':c['fixture_sha256']}),
                'input_layouts':['contiguous']*len(inputs),'output_layouts':['contiguous']*len(outputs),
                'workspace_bytes':None,'baseline':name=='split_sync','numerical_passed':True,'npu_trace_passed':True,
                'requires':['static_gate_up_prepacked']+(['custom_tcl_verified_gain'] if name=='tcl_joint' else []),
                'binding':'experimental two-block adapter; no production binding',
                'capability_scope':'tested static two-block synthetic region; no full-model claim'})
    write_json(root/'book.json',book);selections=[]
    for index,graph in enumerate(graphs):
        r=plan(graph,book,max_region_nodes=12,region_limit=2048)
        write_json(root/f'graph-{index}.json',graph);write_json(root/f'plan-{index}.json',r)
        if not r['selected']['plan']:raise InputError('accepted measurements did not yield a plan')
        selections.append({'shape':result['cases'][index]['shape'],
                           'implementation':r['selected']['plan']['steps'][0]['implementation'],
                           'cost_reduction':r['registered_space_cost_reduction']})
    summary={'status':'passed','selections':selections,'runtime_promotion':False,
             'scope':'experimental candidate library only; memory and full-model gates remain',
             'domain':'hardware_ns','source_sha256':source_sha}
    write_json(root/'summary.json',summary);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('result','device','source','output'):p.add_argument('--'+k,required=True)
    a=p.parse_args();r=build(read_json(a.result),read_json(a.device),file_digest(a.source),a.output);print(r)

if __name__=='__main__':main()
