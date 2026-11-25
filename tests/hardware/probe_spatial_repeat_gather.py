"""Qualify exact nearest x2 copies at the two retained YOLO26 layout ABIs."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--channels', type=int, choices=(64,128,256), required=True)
    cli.add_argument('--size', type=int, choices=(20,40), required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--batch', type=int, choices=(1,2), default=1)
    cli.add_argument('--common', action='store_true', help='Compile the actual common layout family rather than the prototype')
    args = cli.parse_args()
    assert (args.batch,args.channels,args.size) in ((1,256,20),(1,128,40),(2,64,40))
    root = args.output
    root.mkdir(exist_ok=False)
    os.environ['FXBX_TRACE_STEPS'] = '1'
    os.environ['FURIOSA_TORCH_PROFILE'] = 'trace'
    import torch
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB
    from fxbex.settings import npu_lock,delegate_npu_lock
    from tplmachine.tcl_compiler import compile_source
    from tplmachine.tcl_layout import _strides
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.research.npu_lease import external_owners
    torch.set_num_threads(2)
    n,c,h=args.batch,args.channels,args.size
    flat=n*c*h*h
    dimensions=dict(N=n,C=c,H=h,W=h,RH=2,RW=2,OH=h*2,OW=h*2,F=flat,P=flat*4,Row=2)
    header=', '.join(f'{name}={value}' for name,value in dimensions.items())
    source=f'def nearest_gather<{header}>(\n    x: [N,C,H,W]/f32, RH: Axis, RW: Axis, OH: Axis, OW: Axis, F: Axis, P: Axis, Row: Axis\n) -> [N,C,OH,OW]/f32:\n'
    source+=''.join(f'    assert {name} == {value}\n' for name,value in dimensions.items())
    source+=f'''    positions: [F]/i32 = arange(start=0, {flat})
    grid: [N,C,H,W]/i32 = reshape(positions)
    repeated: [N,C,H,RH,W,RW]/i32 = tk.TensorOperation(
        %0 = read(grid, broadcast_to=[N,C,H,RH,W,RW])
        write.to([N,C,H,RH,W,RW]/i32)
    )
    indices: [P]/i32 = reshape(repeated)
    flat: [F]/f32 = reshape(x)
    table: [F,Row]/f32 = tk.TensorOperation(
        %0 = read(flat, broadcast_to=[F,Row])
        write.to([F,Row]/f32)
    )
    expanded: [P,Row]/f32 = gather(table, indices, F)
    chosen: [P]/f32 = slice(expanded, Row, 0)
    y: [N,C,OH,OW]/f32 = reshape(chosen)
    return y
'''
    def spec(shape,kind):
        return dict(shape=shape,stride=list(_strides(shape)),dtype='float32',kind=kind)
    before=spec([n,c,h,h],'user_input')
    after=spec([n,c,h*2,h*2],'intermediate')
    started=perf_counter()
    if args.common:
        from tplmachine.execution_plan import _compile_kernel
        from tplmachine.tcl_layout import build_layout
        operations=[{'op':'repeat_interleave','dim':2,'repeats':2},
                    {'op':'repeat_interleave','dim':3,'repeats':2}]
        source=build_layout(before['shape'],'float32',operations).dsl
        assert 'spatial_indices:' in source
        contract=_compile_kernel(('layout',[before],root/'artifacts',{'operations':operations}))
    else:
        contract=compile_source(source,{'inputs':[dict(before,name='x')],
            'outputs':[dict(after,name='y')],
            'source_identity':{'kind':'exact-integer-nearest-static-gather-probe'}},artifact_root=root/'artifacts').contract
    (root/'source.tc').write_text(source)
    elapsed=perf_counter()-started
    plan=dict(schema='tclmachine.execution-plan.v1',source_metadata={'architecture':'ExactNearestGatherProbe'},
        source_identity={'kind':'isolated-nearest-x2-copy'},compatibility=contract['compatibility'],
        compiler_identity=contract['compiler_identity'],device_config={'fusion':8,'mesh':'single'},
        kernels={'nearest':{key:contract[key] for key in ('edf_path','edf_sha256','abi','expected_num_fusion')}},
        tensors={'x':before,'y':after},entries={'forward':{'inputs':['x'],'outputs':['y'],
        'state_updates':{},'steps':[{'kernel':'nearest','inputs':['x'],'outputs':['y']}]}})
    export_execution_plan(plan,root/'nearest.fxbx')
    report={'status':'compiled_not_npu_validated','compile_prepare_seconds':elapsed,'common_rule':args.common,'cases':[],
        'scope':'two retained layout ABIs; random/IEEE cases only, actual model activations and whole YOLO26 not yet verified'}
    sdk.config.set_cpu_fallback(False)
    with npu_lock() as lease,delegate_npu_lock(lease),torch.inference_mode():
        assert not external_owners()
        with GraphFXB(root/'nearest.fxbx') as runtime:
            for index in range(3):
                rng=torch.Generator().manual_seed(251125+index)
                if index==0:
                    value=torch.randn(before['shape'],generator=rng)
                elif index==1:
                    value=torch.randint(-(1<<31),(1<<31)-1,before['shape'],generator=rng,dtype=torch.int32).view(torch.float32)
                else:
                    bits=torch.tensor([0,-2147483648,1,8388607,2139095040,-8388608,2143289345,2141192193],dtype=torch.int32)
                    value=bits.repeat((flat+7)//8)[:flat].reshape(before['shape']).view(torch.float32)
                expected=value.repeat_interleave(2,2).repeat_interleave(2,3)
                trace=root/f'case-{index}.trace.json'
                with Profiler(str(trace)):
                    actual,=runtime.predict((value,),output_device='furiosa')
                    sdk.current_stream(torch.device('furiosa:0')).synchronize()
                assert actual.shape==expected.shape and actual.dtype==expected.dtype and actual.device.type=='furiosa'
                mismatches=int((actual.cpu().view(torch.int32)!=expected.view(torch.int32)).sum())
                events=json.loads(trace.read_text())['traceEvents']
                coverage=execution_plan_coverage(plan,events)
                cpu=sum(any(token in event.get('name','') for token in ('run_by_cpu','run_on_cpu','cpu_fallback')) for event in events)
                row=dict(index=index,bit_mismatches=mismatches,coverage=coverage,cpu_routes=cpu,
                    passed=mismatches==0 and coverage['npu_confirmed_graphs']==1 and coverage['unknown_graphs']==0 and cpu==0)
                report['cases'].append(row)
                (root/'verification.json').write_text(json.dumps(report,indent=2))
    assert sdk.config.get_cpu_fallback() is False
    report['status']='isolated_npu_passed' if all(row['passed'] for row in report['cases']) else 'isolated_failed'
    (root/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
    return 0 if report['status']=='isolated_npu_passed' else 1


if __name__=='__main__':
    raise SystemExit(main())
