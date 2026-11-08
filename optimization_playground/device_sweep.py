"""Build an RNGD cost book with public whole-MLP TCL estimates; no model weights/NPU."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.metadata
from pathlib import Path
import time
from tplmachine.io import read_json,write_json,digest,file_digest,InputError
from .device_graph import graph_view,region_contract,plan


def mlp_graph(rows,hidden,intermediate,device):
    def spec(shape):return {'shape':shape,'dtype':'bfloat16','layout':'contiguous'}
    def node(name,operator,inputs,shape):
        return {'id':name,'operator':operator,'family':'mlp','attributes':{'output_rounding':'bfloat16'},
                'inputs':inputs,'output':spec(shape),'pure':True}
    return {'device_sha256':digest(device),'inputs':{'x':spec([rows,hidden]),
            'wg':spec([intermediate,hidden]),'wu':spec([intermediate,hidden]),'wd':spec([hidden,intermediate])},
        'nodes':[node('gate','linear_no_bias',['x','wg'],[rows,intermediate]),
                 node('up','linear_no_bias',['x','wu'],[rows,intermediate]),
                 node('silu','silu',['gate'],[rows,intermediate]),
                 node('product','mul',['silu','up'],[rows,intermediate]),
                 node('down','linear_no_bias',['product','wd'],[rows,hidden])],
        'outputs':['down'],'state':'stateless','alias_policy':'fresh_outputs',
        'precision':{'input':'bfloat16','output_rounding':'bfloat16_each_node','reassociation':False},
        'preconditions':{'static_gate_up_prepacked':True},
        'execution_scope':'warm resident MLP; one-time static prepacking excluded and must be separately validated'}


def run(output,cache,workers=4):
    if not 1<=workers<=4:raise InputError('cost sweep workers must be1..4')
    import furiosa.tcl as tcl
    from .official_mlp_kernels import baseline,packed
    from tplmachine.cost_provider import CostEstimator
    from fxbex.settings import npu_lock
    root=Path(output);root.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    provider=CostEstimator(cache)
    device={'architecture':'rngd','target':'renegade-8pe',
            'sdk':importlib.metadata.version('furiosa-torch'),
            'compiler':provider.tool['version'],'compiler_sha256':provider.tool['executable_sha256'],
            'precision_policy':'public-TCL-bf16-intermediate','fusion':8}
    shapes=[(r,h,2*h) for h in (128,256) for r in (1,4,16,32)]+[(1,1024,4096),(128,1024,4096)]
    tasks=[];graphs=[];book={'device':device,'domain':'official_cycles','implementations':[],'transfers':[]}
    # Lock also prevents this CPU work overlapping our owned real NPU latency tests.
    with npu_lock():
        for m,h,n in shapes:
            graph=mlp_graph(m,h,n,device);graphs.append(graph)
            view,specs,consumers,_=graph_view(graph)
            key,inputs,outputs,contract=region_contract(view,specs,consumers,[x['id'] for x in view['nodes']])
            for name,kernel in (('baseline',baseline),('packed',packed)):
                shape={'M':m,'H':h,'N':n}
                if name=='packed':shape['NN']=2*n
                source=tcl.specialize_kernel(kernel,shape).dsl
                path=root/'sources'/f'{m}-{h}-{n}-{name}.tc';path.parent.mkdir(exist_ok=True);path.write_text(source)
                tasks.append((key,contract,path,name,len(inputs),len(outputs)))
        def evaluate(task):
            key,contract,path,name,ni,no=task
            value=provider.evaluate(path,operator='gated_mlp',dtype='bfloat16')
            available=value.get('value_origin')=='official_estimator'
            row={'id':path.stem,'device_sha256':digest(device),'semantic_key':key,'contract':contract,
                 'status':'available' if available else 'unknown',
                 'cost':value.get('estimated_cycles'),'origin':value.get('value_origin'),
                 'source_sha256':file_digest(path),'source':str(path),'evidence_sha256':digest(value),
                 'binding':{'kernel_args':['x','prepacked_gate_up','wd'] if name=='packed' else ['x','wg','wu','wd'],
                            'adapter':'prepacked static gate/up weights' if name=='packed' else 'direct',
                            'validated':False},
                 'input_layouts':['contiguous']*ni,'output_layouts':['contiguous']*no,
                 'workspace_bytes':None,'baseline':name=='baseline',
                 'requires':['static_gate_up_prepacked'] if name=='packed' else [],
                 'capability_scope':'official static estimate only; not NPU/SDK execution support',
                 'numerical_passed':False,'npu_trace_passed':False,'observation':value}
            return row
        with ThreadPoolExecutor(max_workers=workers) as pool:book['implementations']=list(pool.map(evaluate,tasks))
    write_json(root/'book.json',book)
    comparisons=[]
    for graph,(m,h,n) in zip(graphs,shapes):
        path=root/f'graph-{m}-{h}-{n}.json';write_json(path,graph)
        result=plan(graph,book);write_json(root/f'plan-{m}-{h}-{n}.json',result)
        comparisons.append({'shape':[m,h,n],'status':result['status'],
            'baseline_cycles':result['baseline']['plan']['cost'] if result['baseline']['plan'] else None,
            'selected_cycles':result['selected']['plan']['cost'] if result['selected']['plan'] else None,
            'registered_space_cost_reduction':result.get('registered_space_cost_reduction'),
            'search_wall_s':result['search_wall_s']})
    summary={'status':'completed','book':str(root/'book.json'),'device':device,'comparisons':comparisons,
        'observations':len(tasks),'estimated':sum(r['status']=='available' for r in book['implementations']),
        'unknown':sum(r['status']=='unknown' for r in book['implementations']),
        'reused_estimates':sum(r['observation'].get('cached',False) for r in book['implementations']),
        'wall_s':time.monotonic()-started,'npu_calls':0,'runtime_promotion':False,
        'coverage':{'mlp':len(shapes),'cnn':0,'attention':0,'pooling':0,'merge':0,'warboy':0},
        'limits':['costs belong to whole TCL expressions, not old Torch artifacts',
                  'no boundary-transfer costs collected; missing costs block replacements',
                  'workspace/physical peak memory unmeasured; hard memory limits reject unknown workspace',
                  'no end-to-end speedup or physical device ceiling established']}
    write_json(root/'summary.json',summary);return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True);parser.add_argument('--cache',required=True)
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    print(run(args.output,args.cache,args.workers))
