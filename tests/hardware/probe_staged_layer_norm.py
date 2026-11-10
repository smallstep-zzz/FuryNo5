"""Small resident TCL-stage LayerNorm gate; no model capture or registration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from tcl_stage_runtime import _write,package

os.environ['FXBX_TRACE_STEPS']='1'


def _rows(value,width):
    rows=value.reshape(-1,width)
    return rows.repeat((16+rows.shape[0]-1)//rows.shape[0],1)[:16].reshape(1,16,width).contiguous()


def _native_reference(args):
    import torch
    x,w,b=args
    output=torch.native_layer_norm(x,[384],w,b,1e-5)[0]
    _,mean,rstd=torch.native_layer_norm(x,[384],w.float(),b.float(),1e-5)
    return output,mean,rstd


def fixture_cases(directory):
    import torch
    from safetensors.torch import load_file
    for path in sorted(Path(directory).glob('layer-*.safetensors')):
        values=load_file(str(path))
        args=(_rows(values['input'],384),values['weight'],values['bias'])
        if {'native_output','native_mean_fp32','native_rstd_fp32'}<=values.keys():
            expected=(_rows(values['native_output'],384),_rows(values['native_mean_fp32'],1),_rows(values['native_rstd_fp32'],1))
            origin='existing_cached_native_oracle'
        else:
            expected=_native_reference(args)
            origin='in_place_torch_native_layer_norm'
        yield path.name,args,expected,origin
    generator=torch.Generator().manual_seed(667)
    ones=torch.ones(384,dtype=torch.bfloat16);zeros=torch.zeros_like(ones)
    synthetic=[('random',torch.randn(1,16,384,generator=generator).bfloat16(),ones,zeros)]
    x=torch.ones(1,16,384,dtype=torch.bfloat16);x[...,::2]+=2**-7
    synthetic.append(('near_constant',x,ones,zeros))
    x=torch.zeros(1,16,384,dtype=torch.bfloat16);x[...,::2]=torch.finfo(torch.bfloat16).max/4
    synthetic.append(('finite_variance_overflow',x,ones,zeros))
    # Keep even the regrouped gamma*rstd finite while amplifying an input subnormal.
    x=torch.zeros(1,16,384,dtype=torch.bfloat16);x[...,::2]=2**-128
    synthetic.append(('subnormal_amplified',x,torch.full_like(ones,2.**118),zeros))
    x=torch.zeros(1,16,384,dtype=torch.bfloat16)
    x[0,0,0]=float('nan');x[0,1,0]=float('inf');x[0,2,0]=-float('inf');x[0,3]=-0.
    synthetic.append(('nonfinite_signed_zero',x,ones,zeros))
    for name,x,w,b in synthetic:
        expected=_native_reference((x,w,b))
        if name=='subnormal_amplified':
            assert expected[0].isfinite().all() and expected[0].abs().min()>.03
        yield name,(x,w,b),expected,'in_place_torch_native_layer_norm'


def _runtime():
    import torch
    import furiosa.torch as sdk
    import furiosa.torch.config as config
    torch.set_num_threads(2);config.set_cpu_fallback(False)
    sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
    return config


def _trace(plan,path,calls):
    from tplmachine.evidence import execution_plan_coverage
    events=json.loads(path.read_text())['traceEvents']
    tasks={event['name'].split('::Task::',1)[1] for event in events if '::Task::execution_plan::' in event.get('name','')}
    expected={f"execution_plan::forward::{i}::{step['kernel']}" for i,step in enumerate(plan['entries']['forward']['steps'])
              if plan['kernels'][step['kernel']]['execution_kind']=='npu_compute'}
    coverage=execution_plan_coverage(plan,events)
    cpu=sum(event.get('name')=='run_by_cpu' for event in events)
    assert expected and expected<=tasks and coverage['unknown_graphs']==0 and cpu==0
    assert coverage['npu_confirmed_graphs']==coverage['expected_compute_graphs']
    return {'calls':calls,'npu_compute_steps_per_call':len(expected),'coverage':coverage,'cpu_routes':cpu,
            'npu_task_events':sum('::Task::execution_plan::' in event.get('name','') for event in events),
            'trace_path':str(path),'trace_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def smoke(root,fixtures):
    import torch
    import furiosa.torch.compiler as compiler
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    root=Path(root);config=_runtime();plan=package(root,root/'first-stage.fxb',[0])
    name,args,_,_=next(fixture_cases(fixtures))
    assert plan['entries']['forward']['inputs']==['p0','p1','p2']
    variants=[args,(args[0].roll(1,-1),args[1],args[2]),(args[0].roll(3,-1),args[1].roll(1),args[2])]
    def forbidden(*args,**kwargs):raise AssertionError('runtime compilation/subprocess is forbidden')
    trace=root/'first-stage-trace.json'
    with patch.object(compiler,'compile',forbidden),patch.object(torch,'compile',forbidden),patch.object(subprocess,'Popen',forbidden):
        with GraphFXB(root/'first-stage.fxb') as runtime,Profiler(str(trace)):
            actuals=[runtime.predict(values) for values in variants]
    for actual in actuals:
        assert len(actual)==len(plan['entries']['forward']['outputs'])
        for tensor,value in zip(plan['entries']['forward']['outputs'],actual):
            spec=plan['tensors'][tensor]
            assert list(value.shape)==spec['shape'] and str(value.dtype)=='torch.'+spec['dtype']
    assert config.get_cpu_fallback() is False
    summary={'status':'stage_abi_trace_smoke_passed','numerical_gate':'not_claimed; full original LayerNorm gate follows',
             'fixture':name,**_trace(plan,trace,len(variants)),'cpu_fallback_enabled':False}
    _write(root/'smoke-summary.json',summary);print(json.dumps(summary),flush=True)


def _first_pattern(value,reference,mismatch):
    import torch
    indices=mismatch.reshape(-1).nonzero()
    if not indices.numel():return None
    index=int(indices[0,0]);fraction=7 if value.dtype==torch.bfloat16 else 23
    dtype=torch.int16 if fraction==7 else torch.int32
    def pattern(tensor):
        word=int(tensor.view(dtype).reshape(-1)[index]);exponent=(word>>fraction)&255
        trailing=word&((1<<fraction)-1)
        category=('nan' if trailing else 'infinity') if exponent==255 else (('subnormal' if trailing else 'zero') if exponent==0 else 'normal')
        return {'sign':(word>>(fraction+8))&1,'biased_exponent':exponent,'class':category}
    return {'flat_index':index,'actual':pattern(value),'reference':pattern(reference)}


def run(root,fixtures,*,replay=False):
    import torch
    import furiosa.torch.compiler as compiler
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from fxbex.native_fxb import validate_native
    root=Path(root);config=_runtime()
    plan=json.loads((root/'model.plan.json').read_text()) if replay else package(root,root/'model.fxb')
    native=validate_native(root/'model.fxb',verify_official=True)
    cases=list(fixture_cases(fixtures));rows=[];traces=[]
    tolerance={'atol':.03,'rtol':.02,'equal_nan':True}
    prefix='replay-' if replay else ''
    assert len(cases)==27
    def forbidden(*args,**kwargs):raise AssertionError('runtime compilation/subprocess is forbidden')
    for reload_index in range(2):
        trace=root/f'{prefix}trace-{reload_index}.json'
        with patch.object(compiler,'compile',forbidden),patch.object(torch,'compile',forbidden),patch.object(subprocess,'Popen',forbidden):
            with GraphFXB(root/'model.fxb') as runtime,Profiler(str(trace)):
                actuals=[runtime.predict(args) for _,args,_,_ in cases]
        for (name,_,expected,origin),actual in zip(cases,actuals):
            assert len(actual)==3
            comparisons={}
            for field,value,reference in zip(('output','mean','rstd'),actual,expected):
                assert value.shape==reference.shape and value.dtype==reference.dtype
                bits=torch.int16 if reference.dtype==torch.bfloat16 else torch.int32
                raw=value.view(bits)!=reference.view(bits)
                semantic_nan=torch.isnan(value)&torch.isnan(reference)
                finite=torch.isfinite(value)&torch.isfinite(reference)
                mismatch=raw&~semantic_nan
                zero=(value==0)&(reference==0)
                classes=(torch.isnan(value)!=torch.isnan(reference))|(torch.isposinf(value)!=torch.isposinf(reference))|(torch.isneginf(value)!=torch.isneginf(reference))
                comparisons[field]={'mismatches':int(mismatch.sum()),'numel':reference.numel(),
                    'raw_bit_nonidentical_including_nan_payload':int(raw.sum()),
                    'nan_mask_mismatches':int((torch.isnan(value)!=torch.isnan(reference)).sum()),
                    'nonfinite_class_mismatches':int(classes.sum()),
                    'zero_membership_mismatches':int(((value==0)!=(reference==0)).sum()),
                    'signed_zero_mismatches':int((zero&(torch.signbit(value)!=torch.signbit(reference))).sum()),
                    'max_finite_abs':float((value.float()-reference.float()).abs()[finite].max()) if finite.any() else 0.,
                    'first_sign_exponent_class_mismatch':_first_pattern(value,reference,mismatch)}
                if field=='output':
                    comparisons[field]['declared_tolerance_mismatches']=int((~torch.isclose(value.float(),reference.float(),**tolerance)).sum())
            rows.append({'case':name,'reload':reload_index,'reference_origin':origin,'comparisons':comparisons})
        traces.append({'reload':reload_index,**_trace(plan,trace,len(cases))})
    assert config.get_cpu_fallback() is False
    failures=[{'case':row['case'],'reload':row['reload']} for row in rows if any(metric['mismatches'] for metric in row['comparisons'].values())]
    totals={field:{key:sum(row['comparisons'][field][key] for row in rows) for key in
                  ('mismatches','numel','nonfinite_class_mismatches','zero_membership_mismatches','signed_zero_mismatches')}
            for field in ('output','mean','rstd')}
    totals['output']['declared_tolerance_mismatches']=sum(row['comparisons']['output']['declared_tolerance_mismatches'] for row in rows)
    summary={'status':'numerical_rejected' if failures else 'small_contract_numerical_pass',
             'scope':'22 original cached native LayerNorm row fixtures +5 synthetic inputs; no whole model',
             'eps':1e-5,'shape':[1,16,384],'calls':len(rows),'fresh_loads':2,'cases':rows,'failures':failures,'totals':totals,
             'traces':traces,'cpu_fallback_enabled':False,'registration':False,
             'declared_bf16_tolerance':tolerance,
             'declared_bf16_tolerance_passed':not any(row['comparisons']['output']['declared_tolerance_mismatches'] for row in rows),
             'reference_profile':{'torch_version':torch.__version__,'cpu_capability':torch.backends.cpu.get_cpu_capability(),
                                  'output':'original BF16 affine native LayerNorm',
                                  'statistics':'auxiliary FP32 native stats using FP32 affine arguments',
                                  'execution':'CPU reference before profiler; no per-stage CPU model math'},
             'fxb_path':str(root/'model.fxb'),'fxb_sha256':hashlib.sha256((root/'model.fxb').read_bytes()).hexdigest(),
             'native_format_version':native['format_version'],'stage_count':len(plan['entries']['forward']['steps'])}
    _write(root/f'{prefix}summary.json',summary)
    print(json.dumps({key:value for key,value in summary.items() if key not in ('cases','traces','failures')}),flush=True)


def all_phases(root,fixtures):
    from tcl_stage_runtime import available_memory
    root=Path(root);script=Path(__file__).resolve();runtime=script.with_name('tcl_stage_runtime.py')
    while available_memory()<40<<30:time.sleep(2)
    phases=[('first_compile',[str(runtime),'--phase','one','--root',str(root),'--index','0']),
            ('first_abi_trace',[str(script),'--phase','smoke','--root',str(root),'--fixtures',str(fixtures)]),
            ('parallel_compile',[str(runtime),'--phase','remaining','--root',str(root),'--workers','4','--rayon','4']),
            ('native_layer_norm_gate',[str(script),'--phase','run','--root',str(root),'--fixtures',str(fixtures)])]
    rows=[];started=time.monotonic()
    for phase,args in phases:
        before=time.monotonic()
        _write(root/'phase-status.json',{'status':'running','phase':phase,'completed':rows,'compiler_timeout':'none'})
        result=subprocess.run([sys.executable,*args],env=dict(os.environ,RAYON_NUM_THREADS='4'))
        rows.append({'phase':phase,'returncode':result.returncode,'wall_s':time.monotonic()-before})
        if result.returncode:break
        if phase=='parallel_compile' and json.loads((root/'compile-summary.json').read_text())['status']!='all_stages_compiled':break
    finished=len(rows)==len(phases) and rows[-1]['returncode']==0
    numerical=json.loads((root/'summary.json').read_text())['status'] if (root/'summary.json').exists() else 'not_reached'
    _write(root/'phase-status.json',{'status':'completed' if finished else 'phase_rejected','completed':rows,
                                   'numerical_status':numerical,'wall_s':time.monotonic()-started,'compiler_timeout':'none'})
    if not finished:raise RuntimeError('staged LayerNorm phase rejected; retained exact phase logs/receipts')


def prepare_cpu(root,_fixtures):
    """First loader/native ABI gate, then bounded parallel CPU preparation."""
    from fxbex.native_fxb import validate_native
    from tcl_stage_runtime import available_memory,compile_stage,compile_remaining
    root=Path(root);started=time.monotonic();floor=40 << 30
    _write(root/'phase-status.json',{'status':'waiting_memory','raw_available_bytes':available_memory(),
                                   'min_available_bytes':floor,'compiler_timeout':'none','npu_execution':'not_run'})
    while available_memory()<floor:time.sleep(2)
    _write(root/'phase-status.json',{'status':'running','phase':'first_compile','compiler_timeout':'none','npu_execution':'not_run'})
    first=compile_stage(root,0)
    plan=package(root,root/'first-stage.fxb',[0])
    native=validate_native(root/'first-stage.fxb',verify_official=True)
    first.update(native_format_version=native['format_version'],input_count=len(plan['entries']['forward']['inputs']),
                 output_count=len(plan['entries']['forward']['outputs']))
    _write(root/'first-prepare-summary.json',first)
    _write(root/'phase-status.json',{'status':'running','phase':'parallel_compile','first_prepare':first,
                                   'compiler_timeout':'none','npu_execution':'not_run'})
    compiled=compile_remaining(root,workers=4,rayon=2,min_available_bytes=floor)
    if compiled['status']!='all_stages_compiled':raise RuntimeError('retained stage compile rejection')
    plan=package(root,root/'model.fxb')
    native=validate_native(root/'model.fxb',verify_official=True)
    summary={'status':'prepared_native_fxb_cpu_only','first_prepare':first,'stages':len(plan['entries']['forward']['steps']),
             'native_format_version':native['format_version'],'wall_s':time.monotonic()-started,
             'fxb_sha256':hashlib.sha256((root/'model.fxb').read_bytes()).hexdigest(),
             'compiler_timeout':'none','npu_execution':'not_run','registration':False}
    _write(root/'prepare-summary.json',summary);_write(root/'phase-status.json',summary)
    print(json.dumps(summary),flush=True)


def after_prepare(root,fixtures,wait_job):
    """Wait for an existing preparation; verify bytes before acquiring NPU."""
    from tplmachine.research.jobs import wait
    from tplmachine.research.npu_lease import npu_lease
    from tcl_stage_runtime import build_plan
    root=Path(root);receipt=root/'deferred-runtime.json'
    _write(receipt,{'status':'waiting_preparation','prepare_job':str(wait_job),'npu_execution':'not_run'})
    result=wait(wait_job)
    if result['status']!='completed':
        failures=[json.loads(path.read_text()) for path in (root/'records').glob('*.failure.json')]
        first=min(failures,key=lambda row:row['index']) if failures else None
        summary={'status':'not_run_preparation_not_completed','prepare_result':result,'first_stage_rejection':first,
                 'npu_execution':'not_run','registration':False}
        _write(receipt,summary);print(json.dumps(summary),flush=True);return
    prepared=json.loads((root/'prepare-summary.json').read_text())
    if prepared['status']!='prepared_native_fxb_cpu_only':raise ValueError('preparation receipt is not successful')
    plan=build_plan(root)
    if plan!=json.loads((root/'model.plan.json').read_text()):raise ValueError('prepared plan bindings changed')
    for kernel in plan['kernels'].values():
        if hashlib.sha256(Path(kernel['edf_path']).read_bytes()).hexdigest()!=kernel['edf_sha256']:
            raise ValueError('prepared stage EDF hash changed')
    if hashlib.sha256((root/'model.fxb').read_bytes()).hexdigest()!=prepared['fxb_sha256']:
        raise ValueError('prepared native FXB hash changed')
    _write(receipt,{'status':'waiting_canonical_lease','prepare_result':result,'verified_edfs':len(plan['kernels']),
                    'fxb_sha256':prepared['fxb_sha256'],'npu_execution':'not_run'})
    with npu_lease() as lease:
        fd=lease['fd'];env=dict(os.environ,FXBEX_NPU_LOCK_FD=str(fd))
        _write(receipt,{'status':'runtime_active','lease_adopted':True,'fxb_sha256':prepared['fxb_sha256']})
        child=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--phase','replay','--root',str(root),
                              '--fixtures',str(fixtures)],env=env,pass_fds=(fd,))
    summary={'status':'runtime_completed' if child.returncode==0 else 'runtime_rejected','returncode':child.returncode,
             'verified_edfs':len(plan['kernels']),'fxb_sha256':prepared['fxb_sha256'],'lease_adopted':True,
             'registration':False,'runtime_summary':str(root/'replay-summary.json')}
    _write(receipt,summary);print(json.dumps(summary),flush=True)
    if child.returncode:raise RuntimeError('prepared NPU replay failed; retained exact worker log')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('smoke','run','replay','all','prepare-cpu','after-prepare'),required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--fixtures',type=Path)
    parser.add_argument('--wait-job',type=Path)
    args=parser.parse_args()
    if args.phase!='prepare-cpu' and args.fixtures is None:parser.error('--fixtures is required for NPU phases')
    if args.phase=='after-prepare':
        if args.wait_job is None:parser.error('--wait-job is required for after-prepare')
        after_prepare(args.root,args.fixtures,args.wait_job)
    elif args.phase=='replay':run(args.root,args.fixtures,replay=True)
    else:{'smoke':smoke,'run':run,'all':all_phases,'prepare-cpu':prepare_cpu}[args.phase](args.root,args.fixtures)
