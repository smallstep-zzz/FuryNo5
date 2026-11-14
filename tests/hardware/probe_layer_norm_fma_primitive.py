"""Precompile public FMA candidates, then reject numerical failures on tiny NPU inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

os.environ['FXBX_TRACE_STEPS']='1'
os.environ.setdefault('RAYON_NUM_THREADS','2')


def prepare(root,candidate):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tplmachine.accurate_layer_norm import precision_probe_source
    from tplmachine.tcl_compiler import compile_source
    directory=root/candidate
    directory.mkdir(parents=True,exist_ok=False)
    specs=[{'name':f'p{i}','shape':[32],'stride':[1],'dtype':'float32','kind':'user_input','user_index':i} for i in range(3)]
    output={'name':'y','shape':[32],'stride':[1],'dtype':'float32'}
    source=precision_probe_source(candidate)
    (directory/'source.tc').write_text(source)
    started=time.monotonic()
    record=compile_source(source,{'inputs':specs,'outputs':[output],
        'source_identity':{'kind':'research-layer-norm-fma-candidate','candidate':candidate,
                           'admission':'unregistered; numerical gate required'}},artifact_root=root/'artifacts').contract
    kernel={key:record[key] for key in ('edf_path','edf_sha256','abi','expected_num_fusion')}
    plan={'schema':'tclmachine.execution-plan.v1','source_metadata':{'architecture':'LayerNormFmaPrimitive'},
          'source_identity':record['source_identity'],'compatibility':record['compatibility'],
          'compiler_identity':record['compiler_identity'],'device_config':{'fusion':8,'mesh':'single'},
          'tensors':{s['name']:{key:s[key] for key in ('shape','stride','dtype')}|{'kind':'user_input'} for s in specs},
          'kernels':{'candidate':kernel},'entries':{'forward':{'inputs':[s['name'] for s in specs],
          'outputs':['y'],'state_updates':{},'steps':[{'kernel':'candidate','inputs':[s['name'] for s in specs],'outputs':['y']}]}}}
    plan['tensors']['y']={key:output[key] for key in ('shape','stride','dtype')}|{'kind':'intermediate'}
    export_execution_plan(plan,directory/'model.fxb')
    (directory/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    row={'candidate':candidate,'phase':'compiled_not_executed','compile_and_package_s':time.monotonic()-started,
         'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'edf_sha256':record['edf_sha256']}
    (directory/'prepared.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)


def cases():
    tiny=torch.finfo(torch.float32).tiny
    maximum=torch.finfo(torch.float32).max
    triples=[(1+2**-23,1-2**-23,-1.),(maximum,2.,-maximum),(2**-149,1.,0.),
             (tiny,.5,0.),(1+2**-12,1+2**-12,2**-80),(0.,float('inf'),1.),
             (float('inf'),2.,-float('inf')),(-0.,2.,-0.)]
    initial=tuple(torch.tensor([row[column] for row in triples]*4) for column in range(3))
    generator=torch.Generator().manual_seed(613)
    normal=tuple(torch.randn(32,generator=generator) for _ in range(3))
    return [initial,tuple(value.roll(1) for value in initial),normal,tuple(-value for value in normal)]


def run(root,candidate):
    import furiosa.torch as sdk
    import furiosa.torch.config as config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.evidence import execution_plan_coverage
    directory=root/candidate
    row=json.loads((directory/'prepared.json').read_text())
    variants=cases()
    references=[torch.addcmul(c,a,b) for a,b,c in variants]
    config.set_cpu_fallback(False);sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
    with GraphFXB(directory/'model.fxb') as runtime,Profiler(str(directory/'trace.json')):
        actuals=[runtime.predict(values)[0] for values in variants]
    comparisons=[]
    for actual,expected in zip(actuals,references):
        nan=torch.isnan(expected)&torch.isnan(actual)
        different=(actual.view(torch.int32)!=expected.view(torch.int32))&~nan
        indices=different.nonzero().flatten().tolist()
        comparisons.append({'mismatches':len(indices),'indices':indices,
                            'actual_bits':actual.view(torch.int32).tolist(),
                            'expected_bits':expected.view(torch.int32).tolist()})
    events=json.loads((directory/'trace.json').read_text())['traceEvents']
    coverage=execution_plan_coverage(json.loads((directory/'plan.json').read_text()),events)
    tasks=sum('::Task::execution_plan::' in event.get('name','') for event in events)
    cpu=sum(event.get('name')=='run_by_cpu' for event in events)
    assert coverage['npu_confirmed_graphs']==1 and coverage['unknown_graphs']==0 and tasks>0 and cpu==0
    assert config.get_cpu_fallback() is False
    row.update(status='numerical_pass' if not any(c['mismatches'] for c in comparisons) else 'numerical_rejected',
               phase='precompiled_npu_primitive_gate',calls=4,comparisons=comparisons,npu_tasks=tasks,
               cpu_routes=cpu,cpu_fallback_enabled=False,coverage=coverage,
               promotion='not_registered; this primitive gate alone does not qualify LayerNorm')
    (directory/'summary.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--candidate',choices=('compensated','f64'),required=True)
    parser.add_argument('--phase',choices=('prepare','run'),required=True)
    args=parser.parse_args();torch.set_num_threads(2)
    (prepare if args.phase=='prepare' else run)(args.out,args.candidate)
