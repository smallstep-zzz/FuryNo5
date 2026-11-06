"""Identifiable effective costs fitted from completed labels; never learn safety/ABI."""
import math
import statistics
from .io import InputError,digest,file_digest

FEATURES=('kernel_calls','flops','transfer_bytes')

def compatible_record(record,environment):
    c=record.get('contract',{})
    return (record.get('source')=='hardware' and record.get('environment')==environment
        and c.get('unit')=='ns' and c.get('clock_domain')=='host_monotonic'
        and c.get('end_bound')=='exact' and c.get('completion_confirmed') is True
        and c.get('profiling_enabled') is False and record.get('numerical_passed') is True
        and type(record.get('npu_tasks')) is int and record['npu_tasks']>0
        and record.get('cpu_routes')==record.get('unknown_graphs')==0
        and math.isfinite(record.get('duration_ns',float('nan'))) and record['duration_ns']>0)

def predict(profile,features):
    if profile.get('schema')!='tplmachine.effective-cost.v1':raise InputError('unknown cost profile')
    return max(1.,sum(profile['coefficients'][k]*features[k] for k in FEATURES))

def fit_cost(records,environment,previous=None):
    if previous is not None and previous.get('environment')!=environment:raise InputError('cost profile environment mismatch')
    valid=[r for r in records if compatible_record(r,environment)]
    # Repetitions are a single candidate label, not extra independent training rows.
    repeated={}
    for row in valid:repeated.setdefault((row['group'],row['candidate_id']),[]).append(row)
    valid=[dict(rows[0],duration_ns=statistics.median(r['duration_ns'] for r in rows)) for rows in repeated.values()]
    groups=sorted({r['group'] for r in valid})
    if len(groups)<4:return {'status':'collecting','groups':len(groups),'profile':previous,'reason':'need four independent workloads for internal cost fit'}
    # Split by stable group IDs, never by repetitions. Heldout is validation, not a final test.
    hold={g for g in groups if int(digest(g)[:8],16)%4==0}
    if not hold or len(set(groups)-hold)<3:return {'status':'collecting','groups':len(groups),'profile':previous,'reason':'need stable group-disjoint training/validation partition'}
    train=[r for r in valid if r['group'] not in hold];validation=[r for r in valid if r['group'] in hold]
    scales={k:max(1.,max(r['features'][k] for r in train)) for k in FEATURES}
    x=[[r['features'][k]/scales[k] for k in FEATURES] for r in train];y=[r['duration_ns'] for r in train]
    beta=[statistics.median(y)/len(FEATURES)]*len(FEATURES)
    # Nonnegative coordinate descent; correlated terms are effective costs, not physical parameters.
    for _ in range(500):
        for j in range(len(FEATURES)):
            denom=sum(row[j]**2 for row in x)
            if denom:beta[j]=max(0.,sum(row[j]*(v-sum(row[h]*beta[h] for h in range(3) if h!=j)) for row,v in zip(x,y))/denom)
    coefficients={k:beta[j]/scales[k] for j,k in enumerate(FEATURES)}
    profile={'schema':'tplmachine.effective-cost.v1','environment':environment,'coefficients':coefficients,
             'source':'hardware_effective_fit','groups':groups,'training_groups':[g for g in groups if g not in hold],
             'validation_groups':sorted(hold),'identifiability':'effective additive graph cost; transfer/startup/compute may be correlated',
             'hardware_safety_modified':False,'fitter_source_sha256':file_digest(__file__),'data_hash':digest(valid),'automatic_activation':False}
    error=lambda p:statistics.mean(abs(predict(p,r['features'])/r['duration_ns']-1) for r in validation)
    if previous is None:
        previous=dict(profile,coefficients={'kernel_calls':statistics.median(r['duration_ns']/max(1,r['features']['kernel_calls']) for r in train),'flops':0.,'transfer_bytes':0.},source='hardware_call_baseline')
        previous['validation_mape']=error(previous);previous['version']=digest(previous)
    new_error=error(profile);old_error=error(previous)
    accepted=new_error<old_error
    profile['validation_mape']=new_error;profile['version']=digest(profile)
    return {'status':'accepted' if accepted else 'retained_previous','profile':profile if accepted else previous,
            'proposal':profile,'previous_mape':old_error,'validation_mape':new_error,
            'changed_parameters':{k:{'before':None if previous is None else previous['coefficients'][k],'after':coefficients[k]} for k in FEATURES}}

def estimate(features,profile):
    if profile is None:
        return {'predicted_ns':None,'uncertainty':'unmeasured','physical_claim':False}
    return {'predicted_ns':predict(profile,features),'uncertainty':'validation_error_not_confidence_interval',
            'relative_validation_error':profile['validation_mape'],'profile_version':profile['version']}


def simulate_cost(profile,operations,dependencies=None):
    """Use fitted effective costs inside the event simulator; no inferred issue overlap."""
    from .simulate import Task,run_tasks,verify_events
    dependencies=dependencies or [()] * len(operations)
    tasks=[Task(str(i),predict(profile,f),tuple(dependencies[i]),{'effective_graph':1},0)
           for i,f in enumerate(operations)]
    events=run_tasks(tasks,{'effective_graph':1});verify_events(tasks,{'effective_graph':1},events)
    return {'makespan':max(e.end for e in events),'profile_version':profile['version'],
            'unit':'ns','model':'effective graph cost; not instruction-level decomposition'}
