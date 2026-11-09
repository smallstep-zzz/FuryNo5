"""TCLMachine owns graph partitioning and execution contracts; fxbX only consumes."""
from collections import Counter
from hashlib import sha256
import json,os,time
from pathlib import Path


def _json(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _compile_kernel(request):
    """Compile metadata fixtures, never copy/checkpoint model weights to workers."""
    import fcntl,subprocess
    from importlib.metadata import version
    import torch
    from .edf_export import export_edf
    kind,specs,root=request
    root=Path(root);index=root/'kernel-index';index.mkdir(parents=True,exist_ok=True)
    sources={}
    for relative in ('execution_plan.py','graph_capture.py','edf_export.py','tcl_edf.py','tcl_pointwise.py','tcl_embedding.py','aten_kernels.py','research/tcl_linear.py'):
        p=Path(__file__).parent/relative
        if p.exists():sources[relative]=sha256(p.read_bytes()).hexdigest()
    scope={'kind':kind,'specs':specs,'sources':sources,
           'sdk':{p:version(p) for p in ('torch','furiosa-torch','furiosa-tcc')},
           'compiler':subprocess.check_output(['furiosa-tcc','--version'],text=True,timeout=15).strip()}
    key=sha256(_json(scope).encode()).hexdigest();receipt=index/(key+'.json')
    with (index/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():
            record=json.loads(receipt.read_text());p=Path(record['edf_path'])
            if sha256(p.read_bytes()).hexdigest()!=record['edf_sha256']:raise ValueError('retained EDF checksum changed')
            return record|{'compile_reused':True}
        class Region(torch.nn.Module):
            def forward(self,*v):
                if kind=='mm':return torch.mm(*v)
                if kind=='bmm':return torch.bmm(*v)
                if kind=='embedding':return torch.nn.functional.embedding(v[1],v[0])
                if kind in ('linear','linear_relu','batch_linear','batch_linear_relu'):
                    y=torch.nn.functional.linear(*v)
                    return torch.relu(y) if kind.endswith('_relu') else y
                if kind=='add':return v[0]+v[1]
                if kind=='relu':return torch.relu(v[0])
                raise ValueError('unregistered region '+kind)
        args=tuple(torch.empty(s['shape'],dtype=getattr(torch,s['dtype'])) for s in specs)
        with torch.no_grad():ep=torch.export.export(Region(),args,strict=False)
        record=export_edf(ep,args,artifact_root=root).contract
        staged=index/(key+'.'+str(os.getpid())+'.tmp');staged.write_text(_json(record));os.replace(staged,receipt)
        return record|{'compile_reused':False}


def export_model(model,example_inputs,output,*,source_metadata=None,artifact_root=None,
                 state_inputs=None,state_updates=None,user_output_indices=None,compile_workers=4):
    """Generate one declarative plan from frozen Torch graphs, compile and package.

    state_inputs maps positional input indices to stable state IDs; state_updates
    maps those IDs to flat output indices. State tensors start at zero on device.
    Model-level context length is not inferred from these tensor annotations.
    """
    import torch
    from .graph_capture import capture_for_export,normalize_exported
    from .edf_export import bind_exported,_tensor,EDFExportError
    from .aten import lower_aten_node
    if type(compile_workers)!=int or not 1<=compile_workers<=8:raise ValueError('compile_workers must be 1..8')
    output=Path(output).absolute()
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    work=output.parent/(output.name+'.plan');work.mkdir(parents=True,exist_ok=False)
    artifact_root=Path(artifact_root or os.environ.get('TCLMACHINE_ARTIFACT_ROOT',Path.home()/'.local/share/tclmachine/artifacts'))
    started=time.perf_counter()
    ep=normalize_exported(model) if isinstance(model,torch.export.ExportedProgram) else capture_for_export(model,tuple(example_inputs))
    capture_s=time.perf_counter()-started
    preflight={'nodes':len(list(ep.graph.nodes)),
               'op_counts':dict(Counter(str(n.target) for n in ep.graph.nodes if n.op=='call_function')),
               'capture_s':capture_s,'npu_execution':'not_run'}
    try:binding=bind_exported(ep,tuple(example_inputs))
    except EDFExportError as exc:
        (work/'preflight.json').write_text(_json(preflight|{'status':'blocked','code':exc.code,'error':str(exc)[:1000]}))
        raise
    if any(x.requires_grad for x in binding.runtime_args):raise EDFExportError('AUTOGRAD_UNSUPPORTED','freeze model and inputs first')
    metadata=dict(source_metadata or {})
    if not metadata.get('architecture'):
        if isinstance(model,torch.export.ExportedProgram):raise ValueError('exported program requires actual architecture metadata')
        metadata['architecture']=type(model).__module__+'.'+type(model).__qualname__
    tensors={s['name']:{k:v for k,v in s.items() if k not in ('name','user_index')} for s in binding.contract['inputs']}
    user=sorted((s for s in binding.contract['inputs'] if s['kind']=='user_input'),key=lambda s:s['user_index'])
    state_inputs=dict(state_inputs or {});state_updates=dict(state_updates or {})
    if any(type(i)!=int or not 0<=i<len(user) for i in state_inputs) or any(not isinstance(s,str) for s in state_inputs.values()) or len(set(state_inputs.values()))!=len(state_inputs):raise ValueError('invalid state input indices or duplicate IDs')
    if set(state_inputs.values())!=set(state_updates):raise ValueError('every state input needs one explicit output update')
    output_count=len(binding.contract['outputs'])
    if any(type(i)!=int or not 0<=i<output_count for i in state_updates.values()):raise ValueError('state output index out of range')
    visible=list(user_output_indices) if user_output_indices is not None else [i for i in range(output_count) if i not in state_updates.values()]
    if not visible or any(type(i)!=int or not 0<=i<output_count for i in visible) or len(set(visible))!=len(visible):raise ValueError('declare unique valid user-visible outputs')
    names={n.name:n.name for n in ep.graph.nodes if n.op=='placeholder'};states={}
    for i,state in state_inputs.items():
        if not isinstance(state,str) or not state or state in {n.name for n in ep.graph.nodes}:raise ValueError('state ID collides with graph tensor')
        old=user[i]['name'];spec=tensors.pop(old);spec.update(kind='state',initial='zeros');tensors[state]=spec;names[old]=state;states[state]=spec
    groups=[];gaps=[];consumed=set()
    for node in ep.graph.nodes:
        if node.op!='call_function' or node in consumed:continue
        last=node;kind=None
        try:
            target=str(node.target)
            if target in ('aten.linear.default','aten.mm.default','aten.bmm.default','aten.matmul.default'):
                candidate=lower_aten_node(node);kind=candidate.kind
                if kind not in ('linear','mm','batch_linear','bmm'):raise ValueError('unqualified contraction region')
                users=list(node.users)
                if kind in ('linear','batch_linear') and len(users)==1 and str(users[0].target)=='aten.relu.default':last=users[0];consumed.add(last);kind+='_relu'
            elif target in ('aten.add.Tensor','aten.relu.default'):
                if node.kwargs and node.kwargs!={'alpha':1}:raise ValueError('non-default pointwise attributes')
                kind='add' if target=='aten.add.Tensor' else 'relu'
            elif target in ('aten.embedding.default','aten.index_select.default'):
                if target=='aten.embedding.default':
                    if node.kwargs or tuple(node.args[2:]) not in ((),(-1,),(-1,False),(-1,False,False)):raise ValueError('embedding requires default inference attributes')
                elif node.kwargs or len(node.args)!=3 or node.args[1]!=0:raise ValueError('lookup requires index_select axis0')
                kind='embedding'
            else:raise ValueError('no public EDF region rule')
            operands=([node.args[0],node.args[2]] if target=='aten.index_select.default' else list(node.args[:2])) if kind=='embedding' else [v for v in node.args if v is not None]
            if not operands or any(not isinstance(v,torch.fx.Node) for v in operands):raise ValueError('only tensor operands are supported')
            specs=[_tensor(v.meta['val'],v.name) for v in operands];result=_tensor(last.meta['val'],last.name)
            if kind=='embedding':
                weight,indices=specs
                if (len(weight['shape'])!=2 or weight['dtype']!='bfloat16' or indices['dtype']!='int32'
                        or len(indices['shape']) not in (1,2) or result['dtype']!='bfloat16'
                        or result['shape']!=indices['shape']+[weight['shape'][1]]):raise ValueError('embedding requires BF16 table and 1D/2D int32 indices')
                index_tensor=tensors[names[operands[1].name]]
                if index_tensor['kind'] not in ('user_input','parameter','buffer'):raise ValueError('embedding indices require an externally checked value range')
                old=index_tensor.get('value_range',{}).get('max_exclusive',weight['shape'][0])
                index_tensor['value_range']={'min':0,'max_exclusive':min(old,weight['shape'][0])}
            elif any(s['dtype']!='bfloat16' for s in [*specs,result]) or len(specs[0]['shape']) not in (2,3) or len(result['shape'])!=len(specs[0]['shape']):
                raise ValueError('qualified region requires BF16 tensors and 2D/3D activations')
            if kind=='add' and (len(specs)!=2 or specs[0]['shape']!=specs[1]['shape']):raise ValueError('broadcast add is not qualified')
            signature={'kind':kind,'specs':[{k:s[k] for k in ('shape','dtype','stride')} for s in specs]}
            key=sha256(_json(signature).encode()).hexdigest()[:24]
            groups.append({'key':key,'kind':kind,'operands':[v.name for v in operands],'specs':signature['specs'],'output':last.name,'output_spec':result})
            tensors[last.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[last.name]=last.name
        except (ValueError,KeyError) as e:
            gaps.append({'node':node.name,'op':str(node.target),'reason':str(e)[:250],
                         'module_stack':str(node.meta.get('nn_module_stack',{}))[-500:],
                         'source':str(node.meta.get('stack_trace',''))[-800:]})
    if gaps:
        grouped={}
        for gap in gaps:
            key=(gap['op'],gap['reason'])
            if key not in grouped:grouped[key]=dict(gap,occurrences=0)
            grouped[key]['occurrences']+=1
        summary=preflight|{'status':'blocked','code':'EXECUTION_RULE_GAP',
                 'counts':dict(Counter(x['op'] for x in gaps)),'first_failures':gaps[:8],
                 'failure_groups':sorted(grouped.values(),key=lambda g:-g['occurrences'])[:32],
                 'distinct_failure_groups':len(grouped)}
        (work/'preflight.json').write_text(_json(summary))
        raise EDFExportError('EXECUTION_RULE_GAP',f"{len(gaps)} unresolved nodes; first={gaps[0]}; details={work/'preflight.json'}")
    unique={g['key']:g for g in groups}
    requests=[(g['kind'],g['specs'],str(artifact_root)) for g in unique.values()]
    preflight_s=time.perf_counter()-started-capture_s;compile_started=time.perf_counter()
    if len(requests)>1 and compile_workers>1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(compile_workers,len(requests)),mp_context=multiprocessing.get_context('spawn')) as pool:records=list(pool.map(_compile_kernel,requests))
    else:records=[_compile_kernel(r) for r in requests]
    compile_s=time.perf_counter()-compile_started;kernels={};by_key=dict(zip(unique,records))
    for key,record in by_key.items():kernels[key]={k:record[k] for k in ('edf_path','edf_sha256','abi','expected_num_fusion')}
    if not records:raise ValueError('graph has no executable regions')
    first=records[0]
    if any(r['compatibility']!=first['compatibility'] or r['compiler_identity']!=first['compiler_identity'] for r in records):raise ValueError('mixed SDK/compiler outputs')
    steps=[]
    for g in groups:
        record=by_key[g['key']]
        arguments=[names[g['operands'][s['user_index']]] for s in record['inputs']]
        steps.append({'kernel':g['key'],'inputs':arguments,'outputs':[g['output']]})
    output_node=next(n for n in ep.graph.nodes if n.op=='output');outputs=[names[n.name] for n in output_node.args[0]]
    updates={state:outputs[i] for state,i in state_updates.items()}
    for state,target in updates.items():
        if any(states[state][k]!=tensors[target][k] for k in ('shape','dtype','stride')):raise ValueError('state update metadata differs')
    plan={'schema':'tclmachine.execution-plan.v1','source_metadata':metadata,
          'source_identity':binding.contract['source_identity'],'compatibility':first['compatibility'],
          'compiler_identity':first['compiler_identity'],'device_config':{'fusion':8,'mesh':'single'},
          'tensors':tensors,'kernels':kernels,'entries':{'forward':{'inputs':[s['name'] for i,s in enumerate(user) if i not in state_inputs],
              'steps':steps,'outputs':[outputs[i] for i in visible],'state_updates':updates}}}
    (work/'execution-plan.json').write_text(_json(plan))
    from fxbex.execution_fxb import export_execution_plan
    package_started=time.perf_counter()
    result=export_execution_plan(plan,output)
    report={'status':'built_not_runtime_validated','contract_owner':'TCLMachine','output':str(output),
            'plan':str(work/'execution-plan.json'),'regions':len(groups),'unique_kernels':len(unique),
            'reused_kernels':sum(r['compile_reused'] for r in records),'package':result,
            'timings_s':{'capture':capture_s,'binding_and_preflight':preflight_s,'parallel_compile':compile_s,
                         'package':time.perf_counter()-package_started,'total':time.perf_counter()-started}}
    (work/'result.json').write_text(_json(report));return report
