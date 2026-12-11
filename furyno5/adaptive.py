"""Framework-independent bounded sequential experiment selection. No FHA/LLM imports."""
import math
import time
from .io import InputError,digest,write_json,file_digest,read_json
from .costmodel import fit_cost,predict,compatible_record,simulate_cost


def choose(candidates,records,profile,step,*,strategy='adaptive',baseline=None):
    measured={r['candidate_id'] for r in records};remaining=[c for c in candidates if c['id'] not in measured and c.get('legal') is True]
    if not remaining:return None
    if step>0 and step%8==0 and baseline is not None:
        check=next((c for c in candidates if c['id']==baseline and c.get('legal')),None)
        if check is not None:return check,'baseline_repeat'
    if not records and baseline is not None:
        return next((c for c in remaining if c['id']==baseline),remaining[0]),'baseline'
    if strategy=='rule' or profile is None:
        # Farthest logical-cost workload fills missing calibration regions before fitted ranking.
        vectors=[r['features'] for r in records if 'features' in r]
        def novelty(c):
            return min((sum((math.log1p(c['features'][k])-math.log1p(v[k]))**2 for k in ('flops','transfer_bytes','kernel_calls')) for v in vectors),default=1.)
        return max(remaining,key=lambda c:(novelty(c),c['id'])),'exploration'
    if strategy!='adaptive':raise InputError('unknown search strategy')
    if step%4==0:
        # Explicit exploration, not claimed statistical uncertainty.
        return max(remaining,key=lambda c:min(abs(math.log1p(c['features']['flops'])-math.log1p(r['features']['flops'])) for r in records)),'exploration'
    return min(remaining,key=lambda c:simulate_cost(profile,[c['features']])['makespan']),'exploitation'


def run(candidates,runner,*,environment,budget,output=None,baseline=None,records=(),profile=None,strategy='adaptive',store=None):
    required={'max_trials','wall_s','compile_s','npu_s','host_bytes','llm_calls'}
    if set(budget)!=required or any(not math.isfinite(v) or v<0 for v in budget.values()) or budget['llm_calls']!=0:
        raise InputError('explicit finite trial/time/memory/zero-LLM budgets required')
    if len({c['id'] for c in candidates})!=len(candidates):raise InputError('duplicate candidates')
    if profile is not None and profile.get('environment')!=environment:raise InputError('cost profile environment mismatch')
    records=list(records);history=[];spent_compile=spent_npu=0.;started=time.monotonic();current=profile
    for step in range(int(budget['max_trials'])):
        if time.monotonic()-started>=budget['wall_s'] or spent_compile>=budget['compile_s'] or spent_npu>=budget['npu_s']:break
        eligible=[c for c in candidates if c.get('host_bytes',0)<=budget['host_bytes'] and c.get('implementation_available') is True]
        selected=choose(eligible,records,current,step,strategy=strategy,baseline=baseline)
        if selected is None:break
        candidate,purpose=selected
        prediction=None if current is None else predict(current,candidate['features'])
        key=None;cached=None
        if store is not None and purpose!='baseline_repeat':
            cached=store.lookup(environment,candidate)
            if cached and cached['status']=='measured' and not proof_intact(cached['result']):
                store.invalidate(environment,candidate);cached=None
            if cached and cached['status'] in ('measured','failed'):
                result=dict(cached['result'],reused=True,compile_s=0,npu_s=0)
            else:
                key=store.claim(environment,candidate)
                if key is None:break # another live coordinator owns it; do not duplicate
        if cached is None or cached['status'] not in ('measured','failed'):
            job_start=time.monotonic()
            try:result=runner(dict(candidate,measurement_repeat=True) if purpose=='baseline_repeat' else candidate)
            except Exception as exc:
                result={'source':'failed','error_type':type(exc).__name__,'error':str(exc)[:300],
                        'compile_s':time.monotonic()-job_start,'npu_s':0,'status':'failed'}
        observed=result.get('observed_environment',result.get('environment'))
        result=dict(result,candidate_id=candidate['id'],features=candidate['features'],group=candidate['group'],
                    expected_environment=environment,observed_environment=observed)
        if result.get('source')=='hardware' and observed!=environment:
            result.update(source='failed',status='environment_mismatch')
        if result.get('source')=='hardware':
            from .evidence import admit
            result['evidence_admission']=admit(result,environment)
            if not result['evidence_admission']['accepted']:result.update(source='failed',status='evidence_rejected')
        if key is not None:
            semantics=None
            if result.get('source')=='hardware':
                semantics=dict(backend=environment['backend'],compiler_version=environment['packages']['furiosa-tcc'],
                    measurement_scope=environment['measurement_scope'],unit='ns',clock_domain='host_monotonic',
                    completion_confirmed=True,end_bound='exact',phase='inference',context_length=0,
                    cache_state='stateless_warm',profiling_enabled=False,cluster=None)
            store.finish(key,'measured' if semantics else 'failed',result,measurement=semantics)

        if result.get('source') not in ('hardware','failed'):raise InputError('hardware runner returned invalid label source')
        spent_compile+=result.get('compile_s',0);spent_npu+=result.get('npu_s',0);records.append(result)
        fit=fit_cost(records,environment,current)
        if fit['profile'] is not None:
            current=fit['profile']
            if output:
                path=__import__('pathlib').Path(output).parent/'profiles'/(current['version']+'.json')
                if path.exists() and read_json(path)!=current:raise InputError('versioned cost profile was modified')
                if not path.exists():write_json(path,current)
        history.append({'candidate':candidate['id'],'purpose':purpose,'predicted_ns':prediction,
                        'profile_after':None if current is None else current['version'],'fit_status':fit['status'],
                        'parameter_changes':fit.get('changed_parameters',{}) if fit['status']=='accepted' else {},
                        'validation_mape':fit.get('validation_mape'),'previous_mape':fit.get('previous_mape')})
        if output:write_json(output,{'records':records,'history':history,'profile':current,'deployable':False})
    exact=[r for r in records if compatible_record(r,environment)]
    best=min(exact,key=lambda r:r['duration_ns'])['candidate_id'] if exact else None
    best_by_group={g:min((r for r in exact if r['group']==g),key=lambda r:r['duration_ns'])['candidate_id'] for g in {r['group'] for r in exact}}
    return {'best_by_group':best_by_group,'schema':'tplmachine.adaptive-campaign.v1','records':records,'history':history,'profile':current,
            'best':best,'deployable':False,'llm_calls':0,'compile_s':spent_compile,'npu_s':spent_npu,
            'wall_s':time.monotonic()-started,'budget_policy':'admission at job boundaries; in-flight jobs not killed',
            'unimplemented':[c['id'] for c in candidates if not c.get('implementation_available')]}


def proof_intact(record):
    """Never reuse a disk receipt after its bound trace/artifacts have changed."""
    from pathlib import Path
    if 'proof_files' not in record:return False
    root=Path(record['source_path']).parent.resolve()
    return bool(record['proof_files']) and all((root/p).resolve().is_relative_to(root) and not (root/p).is_symlink()
        and (root/p).is_file() and file_digest(root/p)==sha for p,sha in record['proof_files'].items())
