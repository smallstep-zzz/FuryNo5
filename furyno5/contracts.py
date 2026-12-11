"""Model-independent implementation lookup and resumable, bounded support gaps."""
from pathlib import Path
import fcntl
from .io import InputError,digest,read_json,write_json

GAP_FIELDS={'kind','model','revision','location','operator','attributes','inputs','outputs',
            'alias_mutation_state','reproducer','fixture','oracle','error','environment','attempted',
            'test_command','allowed_changes','success','resume_id'}

class Registry:
    def __init__(self,path):self.path=Path(path)
    def entries(self):return read_json(self.path) if self.path.exists() else []
    def register(self,bundle):
        required={'id','contract','source_hash','dependencies','compiler','tests','evidence','unsupported'}
        if set(bundle)!=required or not bundle['tests'] or not bundle['source_hash'] or bundle['evidence'].get('numerical_passed') is not True:
            raise InputError('ImplementationBundle needs explicit conditions and passed correctness evidence')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.with_suffix(self.path.suffix+'.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            entries=self.entries();same=[e for e in entries if e['id']==bundle['id']]
            if same and same[0]!=bundle:raise InputError('implementation ID is immutable')
            if not same:entries.append(bundle);write_json(self.path,entries)
        return bundle['id']
    def lookup(self,contract,compiler):
        return [e for e in self.entries() if digest(e['contract'])==digest(contract) and e['compiler']==compiler]

def support_gap(**fields):
    if set(fields)!=GAP_FIELDS or not fields['test_command'] or not fields['resume_id']:
        raise InputError('SupportGap requires full location/semantics/reproduction/resume contract')
    return dict(schema='tplmachine.support-gap.v1',**fields)

def resolve_or_request(model,registry,compiler,gap_factory):
    implemented={};gaps=[]
    for node in model['nodes']:
        matches=registry.lookup(node['contract'],compiler)
        if matches:implemented[node['id']]=matches[0]['id']
        else:gaps.append(support_gap(**gap_factory(node)))
    return {'resume_id':digest(model),'implementations':implemented,'support_gaps':gaps,
            'model_validation':'required','status':'ready' if not gaps else 'needs_implementation'}

def graph_links(exported,implementation,artifact):
    """Keep many-to-many source metadata; trace IDs require explicit backend records."""
    links=[]
    for node in exported.graph.nodes:
        if node.op not in ('call_function','call_method','call_module'):continue
        links.append({'graph_nodes':[node.name],'operator':str(node.target),
            'source_modules':dict(node.meta.get('nn_module_stack',{})),
            'stack_trace':node.meta.get('stack_trace'),'implementation':implementation,
            'artifact':artifact,'trace_event_ids':[],'attribution':'graph_only_until_runtime_link'})
    return links


class ModelSpec:
    """Explicit graph/source identity. Model names never select execution knowledge."""
    def __init__(self,nodes,*,source,revision):
        if not nodes or len({n['id'] for n in nodes})!=len(nodes):raise InputError('unique graph nodes required')
        self.nodes,self.source,self.revision=nodes,source,revision
    def to_dict(self):
        return {'nodes':[{k:v for k,v in n.items() if k!='registered_implementations'} for n in self.nodes],
                'source':self.source,'revision':self.revision}
    @property
    def identity(self):return digest(self.to_dict())

class WorkloadSpec:
    def __init__(self,inputs,outputs,*,phase='inference',state='stateless',completion='completed_output'):
        if phase not in ('inference','prefill','decode','transfer','load'):raise InputError('unknown workload phase')
        for contract in [*inputs,*outputs]:contract.validate()
        self.inputs,self.outputs,self.phase,self.state,self.completion=inputs,outputs,phase,state,completion
    @property
    def identity(self):return digest({'inputs':[c.fingerprint for c in self.inputs],'outputs':[c.fingerprint for c in self.outputs],
        'phase':self.phase,'state':self.state,'completion':self.completion})

class Target:
    def __init__(self,backend,compiler,device,*,limits=None):
        if backend not in ('torch_runnable','furiosa_opt_native'):raise InputError('separate supported backends required')
        self.backend,self.compiler,self.device,self.limits=backend,compiler,device,limits or {}
    @property
    def identity(self):return digest(vars(self))
