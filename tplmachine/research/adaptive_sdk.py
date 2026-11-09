"""Deferred real SDK adapter for typed static regions; never imported by serving.

A worker retains one graph's inputs/programs and canonical lease until exit.
Use only after draining the managed campaign; no hardware tests run on import.
"""
import argparse,hashlib,os,time
from pathlib import Path
from tplmachine.io import digest,file_digest,read_json,write_json

_SESSION=None


def source_identity(variant):
    import tplmachine.region_families as builder
    base=Path(builder.__file__).parent
    files=[Path(__file__),base/'region_families.py',base/'aten.py',base/'aten_kernels.py',base/'mlp_kernels.py',base/'io.py',base/'evidence.py',base/'research/region_race.py',base/'research/fixtures.py',base/'research/portfolio_mlp.py',base/'research/portfolio_binding.py',base/'research/l2_rules.py',base/'export.py']
    return {'variant':variant,'closure':{str(p.name):file_digest(p) for p in files}}


def make_spec(family,shape,artifact_root,paused_service_root,budget_s=90):
    from tplmachine.region_families import FAMILIES,contract
    from tplmachine.research.region_race import fixture
    from tplmachine.research.fixtures import tensor_digest
    from tplmachine.research.portfolio_binding import observed_environment
    import torch
    torch.set_num_threads(1);args,_=fixture(family,shape)
    c=contract(family,args);c.update(shape=list(shape),fixture_sha256=digest([tensor_digest(v) for v in args]))
    candidates=[{'id':v,'mechanism':{'official':'whole_public_graph','decomposed':'public_decomposition','tcl':'existing_tcl'}[v],
                 'source':source_identity(v)} for v in FAMILIES[family]]
    return {'callback':'tplmachine.research.adaptive_sdk:evaluate','budget_s_per_graph':budget_s,
            'graphs':[{'id':family,'context':{'contract':c,'environment':observed_environment('frontier-paired-v1')},
                       'baseline':candidates[0],'candidates':candidates,
                       'options':{'artifact_root':str(Path(artifact_root).resolve()),'paused_service_root':str(Path(paused_service_root).resolve())}}]}


def _compiled(receipt):
    path=Path(receipt['artifact_path'])
    if not path.is_file() or file_digest(path)!=receipt['artifact_sha256']:raise FileNotFoundError('exact compiled artifact missing/changed')
    return path


def _session(payload):
    global _SESSION
    context=payload['context'];key=digest(context)
    if _SESSION is not None:
        if _SESSION['key']!=key:raise RuntimeError('new graph requires a fresh isolated worker')
        return _SESSION
    import torch,furiosa.torch as ft,fcntl
    from tplmachine.research.npu_lease import npu_lease
    from tplmachine.research.region_race import fixture
    from tplmachine.research.fixtures import tensor_digest
    from tplmachine.region_families import contract
    service=Path(payload['options']['paused_service_root']);state=read_json(service/'state.json')
    wave=payload['options'].get('drained_wave')
    if wave:
        # Only the synchronous librarian after-wave hook supplies this boundary.
        wave=Path(wave).resolve()
        if wave.parent!=service.resolve()/'waves' or not (wave/'summary.json').is_file() or not (wave/'job/result.json').is_file() or state.get('active'):
            raise BlockingIOError('after-wave boundary is not drained')
        lock_name='comparison.lock'
    else:
        finished=read_json(service/'finished.json')
        if finished.get('status')!='paused' or state.get('active'):raise BlockingIOError('managed corpus must be drained and paused')
        lock_name='manager.lock'
    manager=(service/lock_name).open('a')
    try:
        fcntl.flock(manager,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lease=npu_lease();admission=lease.__enter__()
    except BaseException:manager.close();raise
    torch.set_num_threads(1);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single());ft.config.set_cpu_fallback(False)
    try:
        c=context['contract'];args,ref=fixture(c['family'],c['shape'],c['eps'])
        if digest([tensor_digest(v) for v in args])!=context['contract']['fixture_sha256']:raise ValueError('fixture binding changed')
        abi=contract(c['family'],args,c['eps'])
        if abi!={k:v for k,v in c.items() if k not in ('shape','fixture_sha256')}:raise ValueError('region ABI changed')
        resident=tuple(v.to('furiosa:0') for v in args)
        _SESSION={'key':key,'manager':manager,'lease':lease,'admission_wait_s':admission['wait_s'],
                  'abi':digest(abi),'args':args,'resident':resident,'reference':ref,'programs':{},'sync':lambda:ft.current_stream(torch.device('furiosa:0')).synchronize()}
        return _SESSION
    except BaseException:lease.__exit__(None,None,None);manager.close();raise


def _program(receipt,session):
    import furiosa.torch as ft
    if receipt['runtime_binding']!=session['abi']:raise ValueError('compiled runtime ABI differs from resident contract')
    key=(receipt['key'],receipt['artifact_sha256'],receipt['runtime_binding'])
    if key not in session['programs']:
        path=_compiled(receipt)
        session['programs'][key]=ft.Runnable(ft.ir.Runnable.deserialize(path.read_bytes())).to('furiosa:0')
    return session['programs'][key]


def _call(program,session):
    y=program(*session['resident']);session['sync']();return y[0] if isinstance(y,(tuple,list)) else y


def evaluate(payload):
    stage,candidate,state=payload['stage'],payload['candidate'],payload['state'];context=payload['context']
    key=state['key'];variant=candidate['id'];c=context['contract'];family=c['family']
    from tplmachine.research.portfolio_binding import observed_environment
    if observed_environment('frontier-paired-v1')!=context['environment']:
        return {'status':'pending','kind':'resource','reason':'SDK/device environment changed'}
    if candidate['source']!=source_identity(variant):
        return {'status':'pending','reason':'source identity changed; rebuild specification'}
    if stage=='legality':
        from tplmachine.region_families import FAMILIES,admit_shape
        admit_shape(family,c['shape'])
        return {'status':'passed' if variant in FAMILIES[family] else 'failed','kind':'unsupported'}
    if stage=='estimate':
        # Exact optional hints order candidates; missing costs remain explicitly unknown.
        hint=payload['options'].get('hints',{}).get(variant)
        return dict(hint,status='passed',ordering_only=True) if hint else {'status':'pending','reason':'no exact cost hint'}
    if stage=='compile':
        import torch,furiosa.torch as ft
        from tplmachine.research.region_race import fixture
        from tplmachine.region_families import compile_region
        torch.set_num_threads(1);ft.config.set_cpu_fallback(False);ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single())
        args,_=fixture(family,c['shape'],c['eps'])
        try:program,abi=compile_region(family,args,variant,eps=c['eps'])
        except Exception as exc:
            text=str(exc);known=any(t in text.lower() for t in ('not importable','not an operator','not supported'))
            return {'status':'failed','kind':'unsupported' if known else 'error','deterministic':any(t in text.lower() for t in ('not importable','not an operator')),'root_cause':text.split('compile error:')[-1][-500:]}
        raw=bytes(program.serialize());sha=hashlib.sha256(raw).hexdigest();root=Path(payload['options']['artifact_root'])/key;root.mkdir(parents=True,exist_ok=True)
        path=root/(sha+'.runnable')
        if path.exists() and file_digest(path)!=sha:raise ValueError('artifact conflict; preserve and inspect')
        if not path.exists():
            temp=path.with_suffix('.partial');temp.write_bytes(raw);os.replace(temp,path)
        return {'status':'passed','artifact_path':str(path),'artifact_sha256':sha,'runtime_binding':digest(abi),'key':key}
    session=_session(payload)
    if stage=='gate':
        import torch
        from furiosa.torch.profiler import Profiler
        from tplmachine.research.l2_rules import compare
        from tplmachine.research.portfolio_mlp import signal_check
        from tplmachine.evidence import coverage
        artifact=state['stages']['compile'];root=Path(payload['options']['artifact_root'])/key;trace=root/('gate-'+str(time.time_ns())+'.json')
        with torch.inference_mode(),Profiler(str(trace)):
            program=_program(artifact,session)
            for _ in range(20):y=_call(program,session)
            numeric=compare(y,session['reference'],{'atol':.02,'rtol':.02});signal=signal_check(y,session['reference'])
        events=read_json(trace)['traceEvents'];cov=coverage(events,1)
        cpu=sum(any(t in e.get('name','').lower() for t in ('run_by_cpu','run_on_cpu','cpu_fallback')) for e in events)
        if not numeric['passed'] or not signal['passed']:return {'status':'failed','kind':'numerical','key':key,'root_cause':'independent oracle/signal gate failed'}
        if cpu:return {'status':'failed','kind':'cpu_route','key':key,'root_cause':'model CPU route observed'}
        if cov['unknown_graphs']:return {'status':'failed','kind':'trace','key':key,'root_cause':'official NPU trace unavailable'}
        return {'status':'passed','numerical_ok':True,'npu_verified':True,'evidence_kind':'fresh_hardware','key':key,
                'numerical':numeric,'signal':signal,'coverage':cov,'cpu_routes':cpu,
                'trace':str(trace),'trace_sha256':file_digest(trace),'admission_wait_s':session['admission_wait_s']}
    if stage=='measure':
        import torch
        incumbent=state['incumbent'];base=_program(incumbent['compile'],session);contender=_program(state['stages']['compile'],session)
        pairs=[]
        with torch.inference_mode():
            for program in (base,contender):
                for _ in range(5):_call(program,session)
            for i in range(state['requested_pairs']):
                times={}
                for name,program in ([('baseline',base),('candidate',contender)] if i%2==0 else [('candidate',contender),('baseline',base)]):
                    start=time.monotonic_ns()
                    for _ in range(16):_call(program,session)
                    times[name]=(time.monotonic_ns()-start)/16
                pairs.append([times['baseline'],times['candidate']])
        return {'status':'passed','paired_ns':pairs,'evidence_kind':'fresh_hardware','key':key,'incumbent_key':incumbent['key'],
                'timing_scope':'resident complete calls; no compile/load/profile/admission included'}
    raise ValueError('unknown adaptive stage')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--family',required=True);p.add_argument('--shape',nargs=3,type=int,required=True);p.add_argument('--artifacts',required=True);p.add_argument('--paused-service',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    spec=make_spec(a.family,a.shape,a.artifacts,a.paused_service)
    if Path(a.output).exists():raise FileExistsError(a.output)
    write_json(a.output,spec)
if __name__=='__main__':main()


def run_region(family,shape,output,service,cache_root,drained_wave=None):
    """Publish a fresh winner in the existing portfolio-binding contract."""
    import shutil
    from .adaptive_lab import run
    root=Path(output);cache_root=Path(cache_root);cache_root.mkdir(parents=True,exist_ok=True)
    spec=make_spec(family,shape,cache_root/'artifacts',service,budget_s=120)
    if drained_wave:spec['graphs'][0]['options']['drained_wave']=str(drained_wave)
    cache_path=cache_root/(digest(spec['graphs'][0]['context'])+'.json')
    result=run(spec,root/'race',cache=read_json(cache_path) if cache_path.exists() else None)
    write_json(cache_path,read_json(root/'race/compile-cache.json'))
    r=result['results'][0];winner=r.get('winner')
    if not winner:raise RuntimeError('adaptive baseline unverified: '+str(r.get('reason')))
    chosen=winner['candidate']['id'];gate=winner['gate'];compiled=winner['compile'];source=_compiled(compiled)
    shutil.copyfile(source,root/(chosen+'.runnable'))
    c=spec['graphs'][0]['context']['contract']
    receipt={'schema':'tclmachine.region-race.v1','status':'passed','family':family,'shape':list(shape),'eps':c['eps'],
             'selected':chosen,'baseline':'official','environment':spec['graphs'][0]['context']['environment'],
             'proofs':{chosen:{'numerical':gate['numerical'],'signal':gate['signal'],'stages':[{'coverage':gate['coverage'],'cpu_routes':gate['cpu_routes']}] }},
             'artifacts':{chosen:chosen+'.runnable'},'runtime_input_specs':c['inputs'],'fixture_sha256':c['fixture_sha256'],
             'contract':c,'runtime_promotion':False,'full_model_validation':'not_run','optimizer':'adaptive',
             'adaptive_receipt':str(root/'race/result.json')}
    write_json(root/'result.json',receipt);return receipt


def qualified(path,family,shape):
    """Qualification is exact shape/source/environment scoped, never a global switch."""
    from .portfolio_binding import observed_environment
    try:
        report=read_json(path)
        return any(c.get('status')=='adopt' and c['family']==family and c['shape']==list(shape)
                   and c['source']==source_identity('official') and c['environment']==observed_environment('frontier-paired-v1')
                   for c in report['cases'])
    except (OSError,ValueError,KeyError,TypeError):return False
