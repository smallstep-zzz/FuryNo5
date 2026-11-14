"""Gate one small, unregistered compensated LayerNorm against original native Torch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

os.environ['FXBX_TRACE_STEPS']='1'
os.environ.setdefault('RAYON_NUM_THREADS','2')


def prepare(root,eps):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tplmachine.accurate_layer_norm import build_accurate_layer_norm
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.tcl_layout import _strides
    root.mkdir(parents=True,exist_ok=False)
    program=build_accurate_layer_norm((1,16,384),eps)
    (root/'source.tc').write_text(program.dsl)
    shapes=((1,16,384),(384,),(384,))
    specs=[{'name':f'p{i}','shape':list(shape),'stride':list(_strides(shape)),'dtype':'bfloat16',
            'kind':'user_input','user_index':i} for i,shape in enumerate(shapes)]
    outputs=[{'name':name,'shape':list(shape),'stride':list(_strides(shape)),'dtype':dtype}
             for name,shape,dtype in (('y',program.shape,'bfloat16'),('mean',program.stats_shape,'float32'),('rstd',program.stats_shape,'float32'))]
    started=time.monotonic()
    record=compile_source(program.dsl,{'inputs':specs,'outputs':outputs,
        'source_identity':{'kind':'research-compensated-layer-norm','precision':program.precision,
                           'shape':[1,16,384],'eps':eps,'registration':False}},artifact_root=root/'artifacts').contract
    plan={'schema':'tclmachine.execution-plan.v1','source_metadata':{'architecture':'CompensatedLayerNormProbe'},
          'source_identity':record['source_identity'],'compatibility':record['compatibility'],
          'compiler_identity':record['compiler_identity'],'device_config':{'fusion':8,'mesh':'single'},
          'tensors':{s['name']:{key:s[key] for key in ('shape','stride','dtype')}|{'kind':'user_input'} for s in specs},
          'kernels':{'norm':{key:record[key] for key in ('edf_path','edf_sha256','abi','expected_num_fusion')}},
          'entries':{'forward':{'inputs':[s['name'] for s in specs],'outputs':[s['name'] for s in outputs],
          'state_updates':{},'steps':[{'kernel':'norm','inputs':[s['name'] for s in specs],'outputs':[s['name'] for s in outputs]}]}}}
    plan['tensors'].update({s['name']:{key:s[key] for key in ('shape','stride','dtype')}|{'kind':'intermediate'} for s in outputs})
    export_execution_plan(plan,root/'model.fxb')
    (root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    row={'phase':'compiled_not_executed','eps':eps,'compile_and_package_s':time.monotonic()-started,
         'source_sha256':hashlib.sha256(program.dsl.encode()).hexdigest(),'edf_sha256':record['edf_sha256']}
    (root/'prepared.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)


def variants(fixtures):
    from safetensors.torch import load_file
    for path in sorted(fixtures.glob('layer-*.safetensors')):
        values=load_file(str(path))
        rows=values['input'].reshape(-1,384)
        # LayerNorm is independent by row. Preserve original rows and repeat only
        # the one-row decoder fixtures to the same small physical input contract.
        x=rows[:16].repeat((16+min(rows.shape[0],16)-1)//min(rows.shape[0],16),1)[:16].reshape(1,16,384).contiguous()
        yield path.name,(x,values['weight'],values['bias'])
    generator=torch.Generator().manual_seed(667)
    ones=torch.ones(384,dtype=torch.bfloat16);zeros=torch.zeros_like(ones)
    yield 'random',(torch.randn(1,16,384,generator=generator).bfloat16(),ones,zeros)
    x=torch.ones(1,16,384,dtype=torch.bfloat16);x[...,::2]+=2**-7
    yield 'near_constant',(x,ones,zeros)
    x=torch.zeros(1,16,384,dtype=torch.bfloat16);x[...,::2]=torch.finfo(torch.bfloat16).max/4
    yield 'finite_variance_overflow',(x,ones,zeros)
    x=torch.zeros(1,16,384,dtype=torch.bfloat16);x[...,::2]=2**-133
    yield 'subnormal_amplified',(x,torch.full_like(ones,2**120),zeros)
    x=torch.zeros(1,16,384,dtype=torch.bfloat16)
    x[0,0,0]=float('nan');x[0,1,0]=float('inf');x[0,2,0]=-float('inf');x[0,3]=-0.
    yield 'nonfinite_signed_zero',(x,ones,zeros)


def run(root,fixtures):
    import furiosa.torch as sdk
    import furiosa.torch.config as config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.evidence import execution_plan_coverage
    prepared=json.loads((root/'prepared.json').read_text())
    cases=list(variants(fixtures))
    references=[torch.native_layer_norm(args[0],[384],args[1].float(),args[2].float(),prepared['eps']) for _,args in cases]
    config.set_cpu_fallback(False);sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
    with GraphFXB(root/'model.fxb') as runtime,Profiler(str(root/'trace.json')):
        actuals=[runtime.predict(args) for _,args in cases]
    rows=[]
    for (name,_),actual,expected in zip(cases,actuals,references):
        comparisons={}
        for key,value,reference in zip(('output','mean','rstd'),actual,expected):
            assert value.dtype==reference.dtype and value.shape==reference.shape,(key,value.dtype,value.shape,reference.dtype,reference.shape)
            bits=torch.int16 if reference.dtype==torch.bfloat16 else torch.int32
            semantic_nan=torch.isnan(value)&torch.isnan(reference)
            bit_difference=value.view(bits)!=reference.view(bits)
            mismatch=bit_difference&~semantic_nan
            finite=torch.isfinite(value)&torch.isfinite(reference)
            comparisons[key]={'mismatches':int(mismatch.sum()),'numel':reference.numel(),
                              'raw_bit_nonidentical_including_nan_payload':int(bit_difference.sum()),
                              'nan_mask_mismatches':int((torch.isnan(value)!=torch.isnan(reference)).sum()),
                              'max_finite_abs':float((value.float()-reference.float()).abs()[finite].max()) if finite.any() else 0.}
        rows.append({'case':name,'comparisons':comparisons})
    events=json.loads((root/'trace.json').read_text())['traceEvents']
    coverage=execution_plan_coverage(json.loads((root/'plan.json').read_text()),events)
    tasks=sum('::Task::execution_plan::' in event.get('name','') for event in events)
    cpu=sum(event.get('name')=='run_by_cpu' for event in events)
    assert coverage['npu_confirmed_graphs']==1 and coverage['unknown_graphs']==0 and tasks>0 and cpu==0
    assert config.get_cpu_fallback() is False
    failed=[row['case'] for row in rows if any(metric['mismatches'] for metric in row['comparisons'].values())]
    summary=prepared|{'status':'numerical_rejected' if failed else 'small_contract_numerical_pass',
        'calls':len(rows),'cases':rows,'failed_cases':failed,'npu_tasks':tasks,'cpu_routes':cpu,
        'cpu_fallback_enabled':False,'coverage':coverage,'registration':False,
        'scope':'22 cached native LayerNorm input subsets and5 synthetic cases; no whole model or full regression'}
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('prepare','run'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--eps',type=float,default=1e-5)
    parser.add_argument('--fixtures',type=Path)
    args=parser.parse_args();torch.set_num_threads(2)
    if args.phase=='prepare':prepare(args.out,args.eps)
    else:
        if args.fixtures is None:parser.error('--fixtures is required for run')
        run(args.out,args.fixtures)
