"""Compatibility coordinator migrated from FHA; no implicit development-tool imports.

This legacy paired-layout route is retained. New prediction-guided searches use
adaptive.run. Callers inject compiler/runner RPCs and scope/evidence adapters.
"""
import hashlib
import sys
import time
from pathlib import Path
from .experiments import ExperimentStore
from .feedback import select_configuration
from .io import write_json,read_json


def run(output,shapes,socket,*,request,scope_for,evidence_intact,project,rows=(16,8),max_jobs=12,store_path=None,performance=True,model='linear-features'):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    if not 1<=max_jobs<=64 or not 1<=len(shapes)<=32 or any(type(r) is not int or not 1<=r<=64 for r in rows):
        raise ValueError('invalid bounded campaign')
    store=ExperimentStore(store_path or output/'experiments.sqlite');pending={};records=[];jobs=0;start=time.perf_counter()
    project=Path(project)
    sources={'tplmachine.scheduled':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**{p:hashlib.sha256((project/p).read_bytes()).hexdigest() for p in (
        'tools/prepare_linear_feature.py','tools/verify_linear_feature.py','tools/scheduled_linear_tuning.py')}}
    for shape in dict.fromkeys(tuple(s) for s in shapes):
        for row_count in dict.fromkeys([16,*rows]):
            scope=scope_for(*shape,row_count);scope.update(compile_route='cpu_export_core_aten',
                scheduled_sources=sources,performance_isolated=performance)
            if not scope['device_identity_verified']:scope['unverified_run']=time.time_ns()
            candidate={'shape':shape,'rows':row_count}
            old=store.lookup(scope,candidate)
            if old and old['status']=='measured' and not evidence_intact(old['result']['result']['observations'],Path(old['result']['result_path']).parent):
                store.invalidate(scope,candidate);old=None
            if old and old['status'] in ('measured','failed'):
                records.append(old['result']);continue
            if jobs>=max_jobs:continue
            key=store.claim(scope,candidate)
            if key is None:continue
            jobs+=1
            plan=old['result'] if old and old['status']=='running' and old.get('result') else {}
            base=Path(plan.get('scheduled_base',str(output/(key[:20]+'-'+str(time.time_ns())))))
            store.checkpoint(key,{'scheduled_base':str(base)})
            prepared=base/'prepared';verified=base/'verified'
            try:
                cpu=request(socket,'submit',model=model,stage='cpu_reference_export_compile',resource='cpu',threads=None,
                    command=[sys.executable,'-m','tools.prepare_linear_feature','--output',str(prepared),
                             '--in-features',str(shape[0]),'--out-features',str(shape[1]),'--rows',str(row_count)],
                    output=str(base/'cpu-job'),dedupe_key=key+':cpu')
                npu=request(socket,'submit',model=model,stage='npu_verify_benchmark',resource='npu',threads=None,
                    command=[sys.executable,'-m','tools.verify_linear_feature','--prepared',str(prepared),'--output',str(verified)],
                    output=str(base/'npu-job'),after=[cpu['job_id']],
                    isolation='performance' if performance else 'correctness',dedupe_key=key+':npu')
                pending[npu['job_id']]={'key':key,'scope':scope,'shape':shape,'rows':row_count,'verified':verified}
            except Exception as exc:
                failure={'status':'failed','shape':shape,'rows':row_count,'error_type':type(exc).__name__}
                store.finish(key,'failed',failure);records.append(failure)
    # Socket completion callbacks wake this loop; no timed polling and no LLM calls.
    while pending:
        done=request(socket,'wait_any',job_ids=list(pending))
        for completion in done:
            info=pending.pop(completion['job_id']);path=info['verified']/'result.json'
            trial={'shape':info['shape'],'rows':info['rows'],'status':'failed','queue':completion}
            if completion['state']=='completed' and path.is_file():
                raw=read_json(path)
                if evidence_intact(raw['observations'],path.parent):
                    trial.update(status='measured',result_path=str(path),result=raw)
            measurement=None
            if trial['status']=='measured':
                measurement=dict(backend='torch_runnable',compiler_version=info['scope']['packages']['furiosa-tcc'],
                    measurement_scope='completed_host_call_including_D2H',unit='ns',clock_domain='host_monotonic',
                    completion_confirmed=True,end_bound='exact',phase='feature',context_length=1,
                    cache_state='stateless_warm',profiling_enabled=False,cluster=None)
            store.finish(info['key'],trial['status'],trial,measurement=measurement);records.append(trial)
            write_json(output/'progress.json',{'pending_npu_jobs':len(pending),'results_received':len(records),
                'last_job':completion,'llm_calls':0,'last_action':'CPU consumed returned NPU evidence'})
    configurations={}
    if performance:
        for shape in dict.fromkeys(tuple(s) for s in shapes):
            choices=[]
            for trial in records:
                if tuple(trial['shape'])!=shape or trial['status']!='measured':continue
                for mode,seconds in trial['result']['selection']['median_s'].items():
                    choices.append(dict(rows=trial['rows'],input_mode=mode,seconds=seconds))
            selected=select_configuration(choices)
            if selected:configurations[f'{shape[0]}x{shape[1]}:bfloat16']=selected
    result={'schema':'fha.tplmachine-campaign.v1','execution':'scheduled CPU processes -> single NPU -> CPU feedback',
        'compile_route':'cpu_export_core_aten','integration_performance_eligible':False,
        'measurement_scope':'full padded output D2H; not single-row model objective','jobs_executed':jobs,'queued_stages':2*jobs,'llm_calls':0,
        'results':records,'linear_tuning':configurations,'performance_isolated':performance,
        'wall_s':time.perf_counter()-start,'training':store.train_ready(output/'calibration'),
        'deployable':False,'next_gate':'independent full-model state/history/numerical/trace/reload validation'}
    write_json(output/'campaign.json',result);return result

