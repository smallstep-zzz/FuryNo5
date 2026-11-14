"""One entry point for supported family -> adaptive measurements -> frozen FXBEX."""
import os
from pathlib import Path
import subprocess
import sys
from .io import read_json,write_json,InputError,digest,file_digest
from .adaptive import run
from .torch_backend import ProcessRunner,candidates,environment


def optimize(spec,output,budget,*,strategy='adaptive',profile=None,records=()):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    space=candidates(spec)
    from .contracts import ModelSpec,WorkloadSpec,Target,Registry
    from .semantics import TensorContract
    env=dict(environment(),family=spec['family'])
    compiler=digest(env['packages'])
    registry_path=spec.get('registry',str(Path(os.environ.get('XDG_CACHE_HOME',Path.home()/'.cache'))/'tplmachine/implementations.json'))
    registry=Registry(registry_path);nodes=[];workloads={}
    for candidate in space:
        shape=candidate['shape']
        if spec['family']=='gemm':
            m,n,k=shape;inputs=[TensorContract((m,k),'bfloat16',(k,1)),TensorContract((n,k),'bfloat16',(k,1),storage='weights')];outputs=[TensorContract((m,n),'bfloat16',(n,1),storage='output')]
        else:
            rows,columns=shape;inputs=[TensorContract((rows,columns),'bfloat16',(columns,1))];outputs=[TensorContract((rows,),'float32',(1,),storage='output')]
        workloads[candidate['group']]=WorkloadSpec(inputs,outputs).identity
        nodes.append({'id':candidate['id'],'contract':candidate['contract'],
            'registered_implementations':[b['id'] for b in registry.lookup(candidate['contract'],compiler)]})
    model=ModelSpec(nodes,source=spec.get('source','generated semantic graph'),revision=spec.get('revision',digest({k:spec[k] for k in ('family','shapes','chunks')})))
    target=Target(env['backend'],compiler,env['devices'],limits={'host_bytes':budget['host_bytes']})
    write_json(output/'analysis.json',{'model_id':model.identity,'workloads':workloads,'target_id':target.identity,'nodes':nodes,
        'implementation_provider':'registered public core-ATen translators','fha_required':False,'full_model_validation_required':True})
    from .experiments import ExperimentStore
    store=ExperimentStore(output/'measurements.sqlite')
    result=run(space,ProcessRunner(output/'experiments'),environment=env,budget=budget,
        output=output/'progress.json',baseline=space[0]['id'],strategy=strategy,profile=profile,records=records,store=store)
    for record in result['records']:
        if record.get('source')!='hardware' or not record.get('numerical_passed'):continue
        candidate=next(c for c in space if c['id']==record['candidate_id'])
        if any(b['source_hash']==env['implementation_sha256'] for b in registry.lookup(candidate['contract'],compiler)):continue
        registry.register({'id':record['candidate_id']+'-'+compiler[:12]+'-'+env['implementation_sha256'][:12],
            'contract':candidate['contract'],'source_hash':env['implementation_sha256'],
            'dependencies':env['packages'],'compiler':compiler,'tests':['CPU oracle and isolated official NPU trace'],
            'evidence':{k:record[k] for k in ('numerical_passed','npu_tasks','cpu_routes','unknown_graphs')},
            'unsupported':['other shapes/strides/state contracts','unverified full-model integration']})
    result['implementation_registry']=str(registry.path)
    write_json(output/'campaign.json',result);return result


def deliver(result,output,*,group=None):
    """A provisional archive is never a validated BuildBundle; reload twice in fresh workers."""
    from tplmachine.fxb_export.package import build
    from .delivery import build_bundle,package
    output=Path(output);groups=result['best_by_group']
    if group is None:
        if len(groups)!=1:raise InputError('select one workload group for delivery')
        group=next(iter(groups))
    selected=next(r for r in result['records'] if r['candidate_id']==groups[group])
    source=Path(selected['source_path']);provisional=output/'compiled-unvalidated.fxbex'
    build(source,provisional,standalone=True)
    def reload(path,report):
        command=[sys.executable,'-m','tplmachine.torch_backend','reload',str(path),str(report)]
        with (output/(report.name+'.log')).open('w') as log:
            subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
        return read_json(report/'acceptance.json')
    acceptance=reload(provisional,output/'independent-acceptance')
    build_bundle(source,acceptance,selection={'candidate_id':selected['candidate_id'],'profile_version':None if result['profile'] is None else result['profile']['version']})
    final=output/'validated.fxbex';package(source,final)
    final_acceptance=reload(final,output/'packaged-acceptance')
    receipt={'package':str(final),'acceptance':final_acceptance,'status':'validated','published':False}
    write_json(output/'delivery.json',receipt);return receipt
