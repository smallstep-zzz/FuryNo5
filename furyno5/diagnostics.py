"""Evidence-triggered bottleneck packets. Recommendations are not causal proof."""
import math
from collections import defaultdict


def positive(value):
    return type(value) in (int,float) and math.isfinite(value) and value>0


def trace_hotspots(events):
    """Union overlapping intervals per program-local UID, never sum nested spans."""
    groups=defaultdict(list)
    for event in events:
        if '::Task' not in event.get('name','') or event.get('ph')!='X':continue
        start,duration=event.get('ts'),event.get('dur');uid=event.get('args',{}).get('uid')
        if uid is not None and type(start) in (float,int) and math.isfinite(start) and positive(duration):
            groups[str(uid)].append((start,start+duration))
    out=[]
    for uid,intervals in groups.items():
        merged=[]
        for a,b in sorted(intervals):
            if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
            else:merged.append([a,b])
        out.append({'program_local_uid':uid,'union_duration_us':sum(b-a for a,b in merged),'spans':len(intervals)})
    return sorted(out,key=lambda r:-r['union_duration_us'])[:10]


def diagnose(observation,*,cost=None,events=None):
    if isinstance(observation.get('cases'),list):
        packets=[diagnose(r) for r in observation['cases']]
        actions={a['code']:a for packet in packets for a in packet['next_actions']}
        return {'schema':'tclmachine.bottleneck-batch.v1','cases':packets,'next_actions':sorted(actions.values(),key=lambda a:(a['priority'],a['code'])),'runtime_promotion':False}
    facts=[];hypotheses=[];actions=[]
    variants=observation.get('failures') or []
    if variants:facts.append({'code':'candidate_failures','evidence':[{'variant':v.get('variant'),'stage':v.get('stage'),'error':str(v.get('error',''))[:400]} for v in variants[:5]]})
    def finding(code,fact,hypothesis,action,priority):
        facts.append({'code':code,'evidence':fact});hypotheses.append({'code':code,'explanation':hypothesis})
        actions.append({'code':code,'priority':priority,'action':action})
    host=[r for r in observation.get('top_host_elapsed',[]) if positive(r.get('self_s'))]
    if host:
        facts.append({'code':'host_profile_top','evidence':sorted(host,key=lambda r:-r['self_s'])[:3],
                      'scope':'instrumented cProfile self time; cumulative times overlap'})
        io=[r for r in host if any(n in r.get('function','') for n in ('io.open','iterencode','_record_graph')) and r.get('calls',0)>=100]
        if io:finding('warm_audit_io',io,'Repeated instrumentation can dominate host work; this is not CPU model fallback.',
                      'A/B warm logging only; retain first/error/CPU/unknown and full trace, compare outputs.',1)
        launch=[r for r in host if 'furiosa' in r.get('function','') and r.get('calls',0)>=100]
        if launch:finding('dense_launch_boundaries',launch,'Many runtime calls may expose fusion opportunities; nested calls cannot be summed as kernels.',
                          'Compare a closed region against the whole official graph with the same rounding and inputs.',2)
    if observation.get('cpu_routes',0)>0:
        finding('model_cpu_route',{'cpu_routes':observation['cpu_routes']},'Recorded model CPU route may dominate execution.',
                'Locate the exact graph/source contract and reuse or repair its rule before timing.',0)
    if observation.get('coverage',{}).get('unknown_graphs',0)>0:
        finding('execution_evidence_gap',observation['coverage'],'Missing trace is not proof of CPU fallback.',
                'Reproduce the first artifact in an exclusive official lifecycle profiling window; do not promote.',0)
    numeric=observation.get('numerical',{})
    if numeric.get('passed') is False:
        finding('numerical_failure',numeric,'Precision/semantic mismatch must be separated from speed.',
                'Keep baseline; compare intermediate rounding and the independent oracle.',0)
    means=observation.get('mean_ns',{})
    if all(positive(means.get(k)) for k in ('split_sync','split_deferred')):
        gain=1-means['split_deferred']/means['split_sync']
        if gain>.05:finding('synchronization_opportunity',{'reduction':gain},'Avoidable synchronization/host boundaries may be expensive.',
                             'Compare deferred completion with identical artifacts before writing a kernel.',2)
    if all(positive(means.get(k)) for k in ('split_deferred','torch_joint')):
        gain=1-means['torch_joint']/means['split_deferred']
        if gain>.05:finding('region_opportunity',{'reduction':gain},'Region boundaries or compiler visibility are a plausible bottleneck.',
                             'Prefer whole official graph; compare custom TCL only against this stronger baseline.',2)
    cost=cost or {};seconds=cost.get('seconds',cost) if cost else {k:v for k,v in observation.items() if k.endswith('_s')}
    load,wall=seconds.get('load',observation.get('load_s')),seconds.get('execute_phase_excluding_admission',observation.get('execution_wall_s'))
    if positive(load) and positive(wall) and load<=wall and load/wall>.5:
        finding('cold_start_dominated',{'load_s':load,'phase_s':wall},'This request may be load-bound; steady inference is not established.',
                'Measure warm repeated calls separately and retain the loaded model if appropriate.',3)
    waits={k:v for k,v in seconds.items() if 'wait' in k and positive(v) and v>=.1}
    if waits:finding('resource_wait',waits,'Queue/admission delay is separate from kernel execution.',
                     'Review scheduling; do not train kernel latency on waiting time.',4)
    if not observation.get('status'):facts.append({'code':'missing_status','evidence':'input status is unreported'})
    if observation.get('status')=='failed' and not actions:
        finding('unclassified_failure',{'stage':observation.get('stage'),'error':observation.get('first_error',observation.get('message',observation.get('error',(variants[0].get('error') if variants else None))))},
                'Insufficient structured evidence for a root cause.', 'Create a minimal reproduction and request only the first failing phase.',1)
    return {'schema':'tclmachine.bottleneck-packet.v1','facts':facts,'hypotheses':hypotheses,
            'next_actions':sorted(actions,key=lambda x:(x['priority'],x['code'])),'trace_hotspots':trace_hotspots(events or []),
            'shape':observation.get('shape'),'family':observation.get('family'),'dtype':observation.get('input_dtype',(observation.get('contract',{}).get('inputs') or [{}])[0].get('dtype')),'runtime_promotion':False,
            'scope':'evidence-based triage; no 1:1 ATen attribution, utilization-based inference or automatic kernel rewrite'}
