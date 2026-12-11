"""Seal and load the exact measured portfolio winner; never search in forward."""
import argparse,hashlib,math,time
from pathlib import Path
from ..io import read_json,write_json,file_digest,digest,InputError
from .selected_runtime import SelectedRuntime


def observed_environment(protocol='boundary-pair-b30-r256-v1'):
    from ..torch_backend import environment
    e=environment();e.update(measurement_scope='resident_inputs_to_completed_resident_outputs',measurement_protocol_version=protocol);return e


def seal(root):
    root=Path(root);r=read_json(root/'result.json');chosen=r['selected']
    generic=r.get('schema')=='tclmachine.region-race.v1'
    if r.get('status')!='passed' or (chosen not in r.get('artifacts',{}) if generic else chosen not in ('split_sync','split_deferred','torch_joint','tcl_joint')):
        raise InputError('passed measured portfolio required')
    if not r.get('proofs') or chosen not in r['proofs']:raise InputError('selected candidate evidence missing')
    for proof in r['proofs'].values():
        if proof['numerical']['passed'] is not True:raise InputError('numerical evidence missing')
        if not proof.get('stages') or any(x['coverage']['unknown_graphs']!=0 or x['cpu_routes']!=0 for x in proof['stages']):raise InputError('NPU evidence missing')
    name=r['artifacts'][chosen] if generic else ('single' if chosen.startswith('split') else chosen)+'.runnable'
    if Path(name).name!=name:raise InputError('artifact name must be local')
    decision={'schema':'tclmachine.portfolio-binding.v1','selected':chosen,'shape':r['shape'],
              'environment':r['environment'],'artifact_files':{name:file_digest(root/name)},
              'measurement_sha256':file_digest(root/'result.json'),'fixture_sha256':r['fixture_sha256'],
              'full_model_validation':'not_run','runtime_promotion':False}
    if generic:decision.update(family=r['family'],input_specs=r['runtime_input_specs'])
    decision['decision_sha256']=digest(decision)
    path=root/'binding.json'
    if path.exists() and read_json(path)!=decision:raise InputError('binding is immutable')
    if not path.exists():write_json(path,decision)
    return decision


def load(root,*,device='furiosa:0'):
    root=Path(root);d=read_json(root/'binding.json');content={k:v for k,v in d.items() if k!='decision_sha256'}
    if d.get('schema')!='tclmachine.portfolio-binding.v1' or digest(content)!=d['decision_sha256']:
        raise InputError('binding seal changed')
    if file_digest(root/'result.json')!=d['measurement_sha256'] or d['environment']!=observed_environment(d['environment'].get('measurement_protocol_version')):
        raise InputError('measurement or SDK/device environment differs')
    import torch,furiosa.torch as ft
    ft.config.set_cpu_fallback(False);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single())
    chosen=d['selected'];name=next(iter(d['artifact_files']));raw=(root/name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=d['artifact_files'][name]:raise InputError('selected artifact changed')
    program=ft.Runnable(ft.ir.Runnable.deserialize(raw)).to(device)
    if chosen.startswith('split'):
        dag=[{'artifact':name,'inputs':['i0','i1','i2'],'outputs':['mid'],'synchronize_after':chosen=='split_sync'},
             {'artifact':name,'inputs':['mid','i3','i4'],'outputs':['y']}];programs=[program,program]
    else:
        count=len(d.get('input_specs',[])) or 5
        dag=[{'artifact':name,'inputs':['i'+str(i) for i in range(count)],'outputs':['y']}];programs=[program]
    m,h,n=d['shape'];shapes=[(m,h),(2*n,h),(h,n),(2*n,h),(h,n)]
    specs=d.get('input_specs') or [{'shape':list(s),'stride':[s[1],1],'dtype':'bfloat16'} for s in shapes]
    meta={'execution_dag':dag,'artifact_files':d['artifact_files']}
    binding={'decision_sha256':d['decision_sha256'],'selected_candidate_id':chosen,'binding_verified':True}
    return SelectedRuntime(meta,binding,programs,specs,device,lambda:ft.current_stream(torch.device(device)).synchronize())


def validate(root,output):
    import torch
    from .npu_lease import npu_lease
    from .l2_rules import oracle,compare
    from .portfolio_mlp import signal_check
    root=Path(root);output=Path(output);output.mkdir(parents=True,exist_ok=False);r=read_json(root/'result.json');m,h,n=r['shape']
    if r.get('schema')=='tclmachine.region-race.v1':
        from .region_race import fixture
        cpu,ref=fixture(r['family'],r['shape'],r.get('eps',1e-5))
        from .fixtures import tensor_digest
        if digest([tensor_digest(v) for v in cpu])!=r['fixture_sha256']:raise InputError('selection fixture differs')
    else:
        # Same deterministic immutable fixture as the shape-keyed portfolio task.
        torch.manual_seed(1234+int(digest([m,h,n])[:7],16));torch.set_num_threads(1)
        x=torch.randn(m,h,dtype=torch.bfloat16)
        original=[tuple(torch.randn(*s,dtype=torch.bfloat16)/math.sqrt(s[1]) for s in ((n,h),(n,h),(h,n))) for _ in range(2)]
        cpu=(x,*[v for g,u,d in original for v in (torch.cat((g,u)),d)])
        from .fixtures import tensor_digest
        if digest([tensor_digest(v) for v in cpu])!=r['fixture_sha256']:raise InputError('selection fixture differs')
        contract={'family':'gated_mlp','attributes':{'rows':m,'hidden':h,'intermediate':n}}
        ref=oracle(contract,(x,*original[0]))[0];ref=oracle(contract,(ref,*original[1]))[0]
    seal(root)
    write_json(output/'phase.json',{'phase':'NPU_admission_wait'})
    with npu_lease() as lease,torch.inference_mode():
        write_json(output/'phase.json',{'phase':'selected_NPU_validation'})
        from furiosa.torch.profiler import Profiler
        # Include program loading in the SDK clock-reference window. No other program
        # is loaded under this exclusive lease; timing labels are never collected here.
        lifecycle=Profiler(str(output/'lifecycle-trace.json'));lifecycle.__enter__()
        runtime=load(root);resident=tuple(v.to('furiosa:0') for v in cpu)
        try:
            for _ in range(30):y=runtime(*resident)
            numerical=compare(y,ref,{'atol':.02,'rtol':.02});signal=signal_check(y,ref)
            lifecycle.__exit__(None,None,None)
            audit=None
            if not r['selected'].startswith('split'):
                from .selected_runtime import audit_trace_links
                events=read_json(output/'lifecycle-trace.json').get('traceEvents',[])
                audit=audit_trace_links(runtime.last_execution,[{'artifact_sha256':runtime.last_execution['calls'][0]['artifact_sha256'],'events':events}])
            for i in range(3):
                if audit and audit['status']=='npu_trace_observed':break
                _,audit=runtime.profile_call(*resident,trace_dir=output/f'trace-{i}')
                if audit['status']=='npu_trace_observed':break
            result={'status':'passed' if numerical['passed'] and signal['passed'] and audit['status']=='npu_trace_observed' else 'failed',
                    'numerical':numerical,'signal':signal,'audit':audit,'selected':r['selected'],'repeated_calls':30,'npu_admission_wait_s':lease['wait_s'],
                    'full_model_validation':'not_run','runtime_promotion':False}
        finally:runtime.close()
    write_json(output/'result.json',result);write_json(output/'phase.json',{'phase':'completed','status':result['status']});return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--measurement',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    r=validate(a.measurement,a.output);print(r['status']);return 0 if r['status']=='passed' else 1
if __name__=='__main__':raise SystemExit(main())
