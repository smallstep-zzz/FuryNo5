"""Compile the public Rust FMA bridge and its deliberate three-dynamic trait rejection."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault('CARGO_NET_OFFLINE','true')
os.environ.setdefault('RAYON_NUM_THREADS','2')
os.environ['FXBX_TRACE_STEPS']='1'


def traits(root,crate):
    root.mkdir(parents=True,exist_ok=False)
    rows=[]
    for name,extra in (('two_dynamic',[]),('three_dynamic',['--features','three-dynamic-trait'])):
        started=time.monotonic()
        result=subprocess.run(['cargo','furiosa-opt','check','--offline',*extra],cwd=crate,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (root/f'{name}.log').write_text(result.stdout)
        rows.append({'case':name,'returncode':result.returncode,'wall_s':time.monotonic()-started})
    positive,negative=rows
    exact='IntoTernaryOperand' in (root/'three_dynamic.log').read_text()
    summary={'phase':'public_operand_trait_check','rows':rows,
             'two_dynamic_admitted':positive['returncode']==0,
             'three_dynamic_rejected':negative['returncode']!=0 and exact,
             'scope':'Rust public type contract only; no numerical or NPU claim'}
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


def prepare(root,crate):
    import furiosa.tcl as tcl
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    root.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    fma=tcl.visa.from_rust(crate_root=crate,device_function='fma_two_dynamic')
    rust_s=time.monotonic()-started

    @tcl.kernel
    def bridge(p0: tcl.f32[N],p1: tcl.f32[N]) -> tcl.f32[N]:
        y: tcl.f32[N] = tcl.visa.call(fma,p0,p1,
            lowered_inputs=[tcl.DramShape(chip=1,inner_chip=N),tcl.DramShape(chip=1,inner_chip=N)],
            lowered_outputs=[tcl.DramShape(chip=1,inner_chip=N)])
        return y

    source=tcl.specialize_kernel(bridge,{'N':2048}).dsl
    (root/'source.tc').write_text(source)
    specs=[{'name':f'p{i}','shape':[2048],'stride':[1],'dtype':'float32','kind':'user_input','user_index':i} for i in range(2)]
    output={'name':'y','shape':[2048],'stride':[1],'dtype':'float32'}
    record=compile_source(source,{'inputs':specs,'outputs':[output],
        'source_identity':{'kind':'research-public-visa-fma','dynamic_operands':2,'constant_addend':-1}},artifact_root=root/'artifacts').contract
    kernel={key:record[key] for key in ('edf_path','edf_sha256','abi','expected_num_fusion')}
    plan={'schema':'tclmachine.execution-plan.v1','source_metadata':{'architecture':'PublicRustTwoDynamicFma'},
          'source_identity':record['source_identity'],'compatibility':record['compatibility'],
          'compiler_identity':record['compiler_identity'],'device_config':{'fusion':8,'mesh':'single'},
          'tensors':{s['name']:{key:s[key] for key in ('shape','stride','dtype')}|{'kind':'user_input'} for s in specs},
          'kernels':{'fma':kernel},'entries':{'forward':{'inputs':['p0','p1'],'outputs':['y'],'state_updates':{},
          'steps':[{'kernel':'fma','inputs':['p0','p1'],'outputs':['y']}]}}}
    plan['tensors']['y']={key:output[key] for key in ('shape','stride','dtype')}|{'kind':'intermediate'}
    export_execution_plan(plan,root/'model.fxb')
    (root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    row={'status':'compiled_not_executed','rust_compile_s':rust_s,'wall_s':time.monotonic()-started,
         'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'edf_sha256':record['edf_sha256']}
    (root/'summary.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)


def run(root,crate):
    import torch
    import furiosa.torch as sdk
    import furiosa.torch.config as config
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from tplmachine.evidence import execution_plan_coverage
    torch.set_num_threads(2)
    a=torch.tensor([1+2**-23,1.,2.,-2.,0.,3.,-3.,1-2**-12]*256)
    b=torch.tensor([1-2**-23,1.,3.,4.,0.,5.,-5.,1+2**-12]*256)
    generator=torch.Generator().manual_seed(757)
    normal=(torch.randn(2048,generator=generator),torch.randn(2048,generator=generator))
    variants=[(a,b),(a.roll(1),b.roll(1)),normal,tuple(-value for value in normal)]
    references=[torch.addcmul(torch.full_like(left,-1.),left,right) for left,right in variants]
    assert references[0][0]==-2**-46
    config.set_cpu_fallback(False);sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
    trace=root/'trace.json'
    with GraphFXB(root/'model.fxb') as runtime,Profiler(str(trace)):
        actuals=[runtime.predict(values)[0] for values in variants]
    differences=[int((actual.view(torch.int32)!=expected.view(torch.int32)).sum()) for actual,expected in zip(actuals,references)]
    events=json.loads(trace.read_text())['traceEvents']
    coverage=execution_plan_coverage(json.loads((root/'plan.json').read_text()),events)
    tasks=sum('::Task::execution_plan::' in event.get('name','') for event in events)
    cpu=sum(event.get('name')=='run_by_cpu' for event in events)
    assert coverage['npu_confirmed_graphs']==1 and coverage['unknown_graphs']==0 and tasks>0 and cpu==0
    assert config.get_cpu_fallback() is False
    row=json.loads((root/'summary.json').read_text())
    row.update(status='two_dynamic_fma_verified' if not any(differences) else 'numerical_rejected',
               calls=4,bit_mismatches=differences,npu_tasks=tasks,cpu_routes=cpu,cpu_fallback_enabled=False,
               coverage=coverage,first_actual=float(actuals[0][0]),first_expected=float(references[0][0]),
               scope='two dynamic FP32 operands, scalar constant -1 only; not three-dynamic FMA or LayerNorm')
    (root/'runtime-summary.json').write_text(json.dumps(row,indent=2)+'\n')
    print(json.dumps(row),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('traits','prepare','run'),required=True)
    parser.add_argument('--crate',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.phase!='run' and args.crate is None:parser.error('--crate is required for compilation')
    {'traits':traits,'prepare':prepare,'run':run}[args.phase](args.out.absolute(),args.crate.absolute() if args.crate else None)
