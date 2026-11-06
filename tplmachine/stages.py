"""Phase/latency model lowered to the existing independently checked Python/Rust scheduler."""
from dataclasses import dataclass
import math
from .simulate import Task,run_tasks,verify_events
from .io import InputError

@dataclass(frozen=True)
class Stage:
    duration: float
    resources: dict

@dataclass(frozen=True)
class PipelineTask:
    id: str
    latency: float
    initiation_interval: float
    resource: str
    deps: tuple=()
    pipeline_evidence: str|None=None
    queue_capacity: int|None=None

def lower(tasks,capacities,*,mode='candidate',compiler_order=None):
    if mode not in ('candidate','compiler'):raise InputError('unknown schedule mode')
    ids={t.id:i for i,t in enumerate(tasks)}
    if len(ids)!=len(tasks) or not tasks:raise InputError('unique nonempty task IDs required')
    lowered=[];caps=dict(capacities)
    for i,t in enumerate(tasks):
        if (not all(math.isfinite(x) and x>0 for x in (t.latency,t.initiation_interval))
                or t.initiation_interval>t.latency or any(d not in ids for d in t.deps)):
            raise InputError('invalid task latency/dependency')
        if t.initiation_interval<t.latency and not t.pipeline_evidence:raise InputError('pipelining requires explicit evidence')
        deps=tuple(2*ids[d]+1 for d in t.deps)
        if mode=='compiler':
            if compiler_order is None or set(compiler_order)!=set(ids) or len(compiler_order)!=len(ids):raise InputError('explicit compiler issue order required')
            index=compiler_order.index(t.id)
            if index:deps+= (2*ids[compiler_order[index-1]],)
        queue='queue:'+t.resource
        demands={t.resource:1}
        if t.queue_capacity is not None:
            if type(t.queue_capacity) is not int or t.queue_capacity<1:raise InputError('invalid queue capacity')
            if queue in caps and caps[queue]!=t.queue_capacity:raise InputError('inconsistent shared queue capacity')
            caps[queue]=t.queue_capacity;demands[queue]=1
        # Reserve an issue slot for II; the remaining latency occupies only in-flight capacity.
        lowered.append(Task(t.id+':issue',t.initiation_interval,deps,demands,0))
        tail=t.latency-t.initiation_interval
        # Tiny positive tail for nonpipelined tasks is avoided by a one-task special duration.
        lowered.append(Task(t.id+':ready',tail if tail>0 else 1e-12,(2*i,),{queue:1} if t.queue_capacity else {},0))
    return lowered,caps

def simulate_pipeline(tasks,capacities,*,mode='candidate',compiler_order=None,native=None):
    lowered,caps=lower(tasks,capacities,mode=mode,compiler_order=compiler_order)
    if native:
        from .native import run_native
        events=run_native(lowered,caps,'source',native)
    else:events=run_tasks(lowered,caps,'source')
    verify_events(lowered,caps,events);by={e.index:e for e in events}
    spans=[{'id':t.id,'input_ready':max((by[2*next(j for j,x in enumerate(tasks) if x.id==d)+1].end for d in t.deps),default=0),
            'start':by[2*i].start,'result_ready':by[2*i+1].end} for i,t in enumerate(tasks)]
    return {'mode':mode,'events':spans,'makespan':max(s['result_ready'] for s in spans),
            'evidence':'explicit profile; not an RNGD timing claim','approximations':['phase transitions at event boundaries; nonpipelined completion epsilon 1e-12'],'time_bound':'estimate_not_proven_upper_bound'}


def simulate_phases(operations,capacities,*,native=None):
    """Explicit stage DAG. DMA startup/transfer and compute overlap only if declared.

    Resource demands can express integer bandwidth shares. Buffer reuse must name
    every prior consumer as a dependency; no lifetime is inferred from offsets.
    """
    ids={op['id']:i for i,op in enumerate(operations)}
    if len(ids)!=len(operations):raise InputError('duplicate phase')
    tasks=[Task(op['id'],op['duration'],tuple(ids[d] for d in op.get('deps',())),op['resources'],0) for op in operations]
    if native:
        from .native import run_native
        events=run_native(tasks,capacities,'source',native)
    else:events=run_tasks(tasks,capacities,'source')
    verify_events(tasks,capacities,events)
    return {'makespan':max(e.end for e in events),'events':events,'time_bound':'estimate_not_proven_upper_bound'}
