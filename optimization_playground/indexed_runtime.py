"""Explicit binding of a measured winner; no search, compilation or CPU packing in forward."""
from copy import deepcopy
import hashlib
from pathlib import Path
import time
import re
from tplmachine.io import InputError, digest, file_digest


class SelectedRuntime:
    def __init__(self, meta, binding, programs, specs, device, sync):
        self.meta,self.binding,self.programs=meta,binding,programs
        self.specs,self.device,self.sync=specs,device,sync
        self.closed=False
        self.last_execution=None
        slots={f'i{i}':i for i in range(len(specs))};self._plan=[]
        for stage,program in zip(meta['execution_dag'],programs):
            inputs=tuple(slots[n] for n in stage['inputs']);outputs=[]
            for name in stage['outputs']:slots[name]=len(slots);outputs.append(slots[name])
            self._plan.append((stage,program,inputs,tuple(outputs)))
        self._slots=len(slots);self._result_slot=slots['y']

    def __call__(self,*runtime_inputs):
        return self._execute(runtime_inputs)

    def _execute(self,runtime_inputs,observer=None):
        if self.closed:raise InputError('selected runtime is closed')
        if len(runtime_inputs)!=len(self.specs):raise InputError('runtime input arity mismatch')
        for value,spec in zip(runtime_inputs,self.specs):
            if (list(value.shape)!=spec['shape'] or list(value.stride())!=spec['stride']
                    or str(value.dtype).removeprefix('torch.')!=spec['dtype']
                    or str(value.device)!=self.device or getattr(value,'requires_grad',False)):
                raise InputError('runtime tensor differs from selected input contract')
        self.last_execution=None
        values=list(runtime_inputs)+[None]*(self._slots-len(runtime_inputs))
        calls=[];start=time.monotonic_ns()
        try:
            for index,(stage,program,input_slots,output_slots) in enumerate(self._plan):
                args=[values[i] for i in input_slots]
                output=program(*args) if observer is None else observer(index,stage,program,args)
                output=list(output) if isinstance(output,(tuple,list)) else [output]
                if len(output)!=len(stage['outputs']):raise InputError('selected stage output arity mismatch')
                for slot,value in zip(output_slots,output):values[slot]=value
                if stage.get('synchronize_after'):self.sync()
                calls.append({'artifact':stage['artifact'],
                    'artifact_sha256':self.meta['artifact_files'][stage['artifact']]})
            self.sync()
        except BaseException:
            self.last_execution={**self.binding,'completed':False,'calls':calls,'npu_execution':'unknown'}
            raise
        self.last_execution={**self.binding,'completed':True,'calls':calls,
            'host_call_and_completion_ns':time.monotonic_ns()-start,
            'attribution':'verified file → loaded callable → host invocation; not NPU trace proof',
            'npu_execution':'unknown','model_validation':'not_run'}
        return values[self._result_slot]

    def profile_call(self,*runtime_inputs,trace_dir,profiler_factory=None):
        """Collect each invoked stage exclusively; profiling is outside latency labels."""
        from tplmachine.io import read_json,write_json
        if profiler_factory is None:
            from furiosa.torch.profiler import Profiler
            profiler_factory=Profiler
        root=Path(trace_dir);root.mkdir(parents=True,exist_ok=False)
        traces=[]
        def observe(index,stage,program,args):
            path=root/f'stage-{index}.json'
            with profiler_factory(str(path)):
                output=program(*args);self.sync()
            events=read_json(path).get('traceEvents',[])
            traces.append({'artifact_sha256':self.meta['artifact_files'][stage['artifact']],
                           'events':events})
            return output
        output=self._execute(runtime_inputs,observe)
        report=audit_trace_links(self.last_execution,traces)
        write_json(root/'selected_execution.json',report)
        return output,report

    def close(self):
        self.closed=True;self.programs.clear();self._plan.clear()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def prepare_selected(decision,meta,expected_environment,*,device='furiosa:0',load_program=None,synchronize=None):
    """Consume prepared runtime inputs, including already packed static weights.

    Original model inputs must be adapted outside this API and revalidated. In
    particular dynamic image patches must not be silently packed on the CPU.
    Custom loaders are trusted SDK adapters/test seams, not execution attestation.
    """
    from tplmachine.research.selection import verify_binding
    if not isinstance(device,str) or not re.fullmatch(r'furiosa:[0-9]+',device):
        raise InputError('an explicit furiosa device is required')
    meta=deepcopy(meta)
    binding=verify_binding(decision,meta,expected_environment)
    binding['runtime_adapter_sha256']=file_digest(__file__)
    original=meta
    specs=meta.get('runtime_input_specs')
    if specs is None:
        if meta.get('execution_dag'):raise InputError('partitioned plans need explicit runtime input specs')
        specs=meta['workload']['contract']['inputs']
    for spec in specs:
        if any(k not in spec for k in ('shape','stride','dtype')):raise InputError('incomplete selected input contract')
    if not meta.get('execution_dag'):
        meta=dict(meta,artifact_files={'candidate.runnable':meta['artifact_sha256']},
            execution_dag=[{'artifact':'candidate.runnable','inputs':[f'i{i}' for i in range(len(specs))],'outputs':['y']}])
    defined={f'i{i}' for i in range(len(specs))}
    for stage in meta['execution_dag']:
        if (stage['artifact'] not in meta['artifact_files'] or not stage['outputs']
                or len(set(stage['outputs']))!=len(stage['outputs'])
                or any(name not in defined for name in stage['inputs'])
                or any(name in defined for name in stage['outputs'])):
            raise InputError('invalid selected execution DAG')
        defined.update(stage['outputs'])
    if 'y' not in defined:raise InputError('selected graph has no final output y')
    if load_program is None:
        from tplmachine.research.backend import scope
        observed=scope(expected_environment.get('measurement_protocol_version'))
        verify_binding(decision,original,observed)
        if observed.get('fusion')!=8 or observed.get('mesh')!='Single':
            raise InputError('selected runtime currently requires fusion 8 / Single')
        import furiosa.torch as ft
        import torch
        ft.config.set_cpu_fallback(False)
        ft.set_fusion(8);ft.set_mesh_kind(ft.MeshKind.Single())
        def load_program(path,sha):
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=sha:raise InputError('selected artifact changed before loading')
            return ft.Runnable(ft.ir.Runnable.deserialize(raw)).to(device)
        synchronize=lambda:ft.current_stream(torch.device(device)).synchronize()
    if synchronize is None:raise InputError('a completion adapter is required')
    programs=[]
    try:
        for stage in meta['execution_dag']:
            name=stage['artifact']
            programs.append(load_program(Path(meta['output'])/name,meta['artifact_files'][name]))
        # Recheck after loader side effects; do not bind a stale decision.
        verify_binding(decision,original,expected_environment)
        return SelectedRuntime(meta,binding,programs,deepcopy(specs),device,synchronize)
    except BaseException:
        programs.clear();raise


def prepare_measured_plan(metas,observations,expected_environment,*,baseline_id,min_gain=.05,**runtime_options):
    """Select once from whole-plan evidence and bind that exact prepared artifact."""
    from tplmachine.research.selection import select_measured_plan
    metas=list(metas)
    decision=select_measured_plan(metas,observations,expected_environment,
                                  baseline_id=baseline_id,min_gain=min_gain)
    meta=next(m for m in metas if m['candidate_id']==decision['selected_candidate_id'])
    return prepare_selected(decision,meta,expected_environment,**runtime_options)


def audit_trace_links(execution,stage_traces):
    """Join exclusive per-stage SDK traces to the observed invocation order.

    Task UIDs are local to each loaded program, so there is no forced 1:1 ATen
    mapping. Trace collection itself belongs to the existing official profiler.
    """
    from tplmachine.evidence import coverage
    if not execution or execution.get('completed') is not True:raise InputError('no completed selected execution')
    calls=execution['calls']
    if len(stage_traces)!=len(calls):raise InputError('trace count differs from invoked stage count')
    links=[]
    for call,trace in zip(calls,stage_traces):
        if trace.get('artifact_sha256')!=call['artifact_sha256']:raise InputError('trace attribution differs from invoked artifact')
        events=trace['events'];cov=coverage(events,1)
        cpu=sum(any(k in e.get('name','').lower() for k in ('run_by_cpu','run_on_cpu','cpu_fallback')) for e in events)
        links.append({**call,'trace_events_sha256':digest(events),'coverage':cov,'cpu_routes':cpu})
    status='cpu_model_route_observed' if any(x['cpu_routes'] for x in links) else (
        'unknown' if any(x['coverage']['unknown_graphs'] for x in links) else 'npu_trace_observed')
    return {'status':status,'decision_sha256':execution['decision_sha256'],
            'links':links,'scope':'trusted exclusive stage trace collector; no hardware attestation or ATen 1:1 mapping'}
