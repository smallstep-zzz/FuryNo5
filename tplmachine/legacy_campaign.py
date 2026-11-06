"""Legacy bounded layout campaign: TPLMachine owns orchestration; FHA injects execution."""
import hashlib
from pathlib import Path
import statistics
import time
from .experiments import ExperimentStore
from .feedback import select_configuration
from .io import digest,read_json,write_json


def calibration_record(prediction,scope,shape,seconds):
    from tplmachine.calibration import vector
    if set(prediction)!={'profile_hash','predicted','total_work','total_transfer_bytes','operation_count'}:
        raise ValueError('analytical prediction requires only profile hash and four analytical features')
    vector(prediction)
    if not isinstance(prediction['profile_hash'],str) or len(prediction['profile_hash'])!=64:
        raise ValueError('analytical profile requires a SHA256 fingerprint')
    return dict(prediction,id=digest({'scope':scope,'shape':shape}),group=digest({'shape':shape}),
        program_hash=digest({'shape':shape,'candidate':'materialized16'}),measured=seconds*1e9,source='hardware',unit='ns',
        environment={'device':digest(scope['devices']),'compiler':str(scope['packages']['furiosa-tcc']),
            'sdk':str(scope['packages']['furiosa-torch']),'firmware':digest([d.get('firmware_version') for d in scope['devices']]),
            'scope':'padded_linear_completed_D2H:'+digest(scope['sources']),
            'clock_policy':digest([{k:d.get(k) for k in ('core_clock','governor')} for d in scope['devices']])})


def conservative_plan(report,*,evidence_intact):
    """Keep legacy row count; choose only already-gated layout trials. No execution."""
    from tplmachine.integrations import padded_linear_trials
    from tplmachine.feedback import select_measured
    configs={}
    for job in report['results']:
        if job['rows']!=16 or job['status']!='measured':continue
        path=Path(job['result_path']);raw=read_json(path)
        if not evidence_intact(raw['observations'],path.parent):continue
        shape=job['shape']
        selection=select_measured(padded_linear_trials(*shape,rows=16)['trials'],raw['observations'],raw['scope'])
        if selection['median_s']:
            configs[f'{shape[0]}x{shape[1]}:bfloat16']={'rows':16,'input_mode':selection['selected']}
    return dict(report,linear_tuning=configs,deployable=False,
                strategy='legacy_rows_only; independent integration still required')


def campaign(output,shapes,rows=(16,8,4,1),*,max_jobs=4,timeout=1800,predictions=None,store_path=None,scope_for,execute_job,evidence_intact):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if (not 1<=max_jobs<=256 or not 1<=timeout<=86400 or not 1<=len(shapes)<=32
            or any(type(n) is not int or not 1<=n<=64 for n in rows)):
        raise ValueError('invalid campaign limits')
    rows=list(dict.fromkeys([16,*rows]))
    store=ExperimentStore(store_path or output/'experiments.sqlite');jobs=0;results=[];configs={}
    for shape in dict.fromkeys(tuple(s) for s in shapes):
        if len(shape)!=2 or any(type(n) is not int or not 1<=n<=16384 for n in shape):
            raise ValueError('shape must contain two bounded feature dimensions')
        scope=scope_for(*shape,16)
        scope['campaign_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        if not scope['device_identity_verified']:scope['unverified_run']=time.time_ns()
        modes=[]
        for row_count in rows:
            candidate={'rows':row_count};old=store.lookup(scope,candidate)
            if (old and old['status']=='measured'
                    and not evidence_intact(old['result']['result']['observations'],Path(old['result']['path']).parent)):
                store.invalidate(scope,candidate);old=None
            if old and old['status'] in ('measured','failed') and scope['device_identity_verified']:
                trial=old['result']
            else:
                if jobs>=max_jobs:continue
                key=store.claim(scope,candidate)
                if key is None:continue
                jobs+=1
                directory=output/(key[:24]+'-'+str(time.time_ns()))
                trial=execute_job(directory,shape,row_count,timeout)
                expected=dict(scope);expected.pop('campaign_source_sha256',None);expected.pop('unverified_run',None)
                expected['workload']=[1,row_count,*shape]
                if trial['status']=='measured' and trial['result'].get('scope')!=expected:
                    trial={'status':'failed','error_type':'MeasurementScopeMismatch','path':trial.get('path')}
                measurement=dict(backend='torch_runnable',compiler_version=scope['packages']['furiosa-tcc'],
                    measurement_scope='completed_host_call_including_D2H',unit='ns',clock_domain='host_monotonic',
                    completion_confirmed=True,end_bound='exact',phase='feature',context_length=1,
                    cache_state='stateless_warm',profiling_enabled=False,cluster=None)
                calibration=None
                # One baseline per independent shape; variants/repetitions are NOT independent groups.
                prediction=(predictions or {}).get(f'{shape[0]}x{shape[1]}')
                if trial['status']=='measured' and row_count==16 and prediction and scope['device_identity_verified']:
                    base=next(r for r in trial['result']['observations'] if r['input_mode']=='materialized')
                    if base['exact_match'] and base['npu_tasks']>0 and base['cpu_routes']==base['unknown_graphs']==base['compiler_calls_during_measurement']==0:
                        try:calibration=calibration_record(prediction,scope,shape,statistics.median(base['samples_s']))
                        except ValueError as exc:trial['training_input_error']=str(exc)
                store.finish(key,trial['status'],trial,
                             measurement=measurement if trial['status']=='measured' else None,calibration=calibration)
            results.append({'shape':shape,'rows':row_count,'status':trial['status'],
                            'wall_s':trial.get('wall_s'),'result_path':trial.get('path')})
            if trial['status']!='measured':continue
            selection=trial['result']['selection']
            for mode,seconds in selection['median_s'].items():
                modes.append({'rows':row_count,'input_mode':mode,'seconds':seconds})
        selected=select_configuration(modes)
        if selected:configs[f'{shape[0]}x{shape[1]}:bfloat16']=selected
    training=store.train_ready(output/'calibration')
    result={'schema':'fha.tplmachine-campaign.v1','jobs_executed':jobs,'llm_calls':0,
            'results':results,'linear_tuning':configs,'training':training,
            'deployable':False,'next_gate':'independent model capture, state/history/numerical/trace and reload acceptance'}
    write_json(output/'campaign.json',result)
    return result

