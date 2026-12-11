"""FuryNo5 owns graph partitioning and execution contracts; fxbX only consumes."""
from collections import Counter
from hashlib import sha256
import json,os,time
from pathlib import Path

from .compiler_registry import (SEMANTIC_COMPILERS as _SEMANTIC_COMPILERS,
                                VALUE_KINDS as _VALUE_KINDS, compiler_sources)


def _compiler_source_identity(kind,root=None):
    """Fingerprint compiler dependencies, not unrelated capture/rule edits."""
    import inspect
    root=Path(root or Path(__file__).parent)
    return {'schema':'compiler-source-dependencies.v2','entrypoint':_SEMANTIC_COMPILERS.get(kind),
            'recipe_sha256':sha256(inspect.getsource(_compile_kernel).encode()).hexdigest(),
            'files':{p:sha256((root/p).read_bytes()).hexdigest() for p in sorted(compiler_sources(kind))}}


def _node_scope(node):
    """Deepest module path of an FX node ('' for model-level ops): stage/fusion boundaries."""
    stack=node.meta.get('nn_module_stack') or {}
    paths=[v[0] for v in stack.values() if isinstance(v,(tuple,list)) and v and isinstance(v[0],str)]
    return paths[-1] if paths else ''


def _json(value):return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def _merge_buffer_guards(destination,dependencies):
    """All compile-time specializations use one checked runtime guard ledger."""
    for dependency in dependencies:
        guard={key:dependency[key] for key in ('target','shape','dtype','sha256')}
        old=destination.setdefault(guard['target'],guard)
        if old!=guard:raise ValueError('static buffer changed during preparation')


def _bind_value_alias(node,names,tensors,prepared=()):
    """Reuse ATen aliases or static views with the same physical indexing."""
    import torch
    if node.target==torch.ops.aten.clone.default:
        # A prepared constant is materialized contiguously, so a contiguous clone of it is the same value. Without
        # this, the static-value budget can prepare a transpose but not its clone, which then has no rule.
        source=node.args[0] if len(node.args)==1 and isinstance(node.args[0],torch.fx.Node) else None
        after=node.meta.get('val')
        if (source is None or source not in prepared or not isinstance(after,torch.Tensor)
                or set(node.kwargs)-{'memory_format'} or node.kwargs.get('memory_format',torch.contiguous_format)!=torch.contiguous_format):
            return False
        target=names[source.name];spec=tensors[target]
        if (spec['shape']!=list(after.shape) or spec['dtype']!=str(after.dtype).removeprefix('torch.')
                or spec['stride']!=list(after.stride()) or after.storage_offset()!=0):
            return False
        names[node.name]=target
        return True
    explicit=node.target in (torch.ops.aten.alias.default,torch.ops.aten.detach.default)
    internal_alias = node.target == torch.ops.aten.alias.default and all(user.op != 'output' for user in node.users)

    def same_stride(shape, left, right):
        return (len(shape) == len(left) == len(right)
                and all(a == b or (internal_alias and size == 1 and a >= 0 and b >= 0)
                        for size, a, b in zip(shape, left, right)))

    if explicit:
        if len(node.args)!=1 or node.kwargs or not isinstance(node.args[0],torch.fx.Node):
            raise ValueError('alias requires one tensor input without attributes')
    elif (node.target not in (torch.ops.aten.view.default,torch.ops.aten.reshape.default)
          or len(node.args)!=2 or node.kwargs or not isinstance(node.args[0],torch.fx.Node)
          or not isinstance(node.args[1],(tuple,list)) or any(type(s) is not int for s in node.args[1])):
        return False
    source=node.args[0];before=source.meta.get('val');after=node.meta.get('val')
    if (not isinstance(before,torch.Tensor) or not isinstance(after,torch.Tensor)
            or before.requires_grad or after.requires_grad
            or before.layout!=torch.strided or after.layout!=torch.strided
            or before.device.type!='cpu' or before.device!=after.device
            or any(type(s) is not int for s in (*before.shape,*after.shape,*before.stride(),*after.stride(),
                                                before.storage_offset(),after.storage_offset()))
            or before.dtype!=after.dtype or tuple(before.shape)!=tuple(after.shape)
            or not same_stride(after.shape,before.stride(),after.stride())
            or before.storage_offset()!=after.storage_offset()):
        if explicit:raise ValueError('alias requires identical shape/dtype/stride/offset metadata')
        return False
    target=names[source.name];spec=tensors[target]
    if (list(after.shape)!=spec['shape'] or not same_stride(after.shape,after.stride(),spec['stride'])
            or str(after.dtype).removeprefix('torch.')!=spec['dtype']):
        raise ValueError('alias differs from its bound tensor contract')
    names[node.name]=target
    return True


def _compile_kernel(request):
    """Compile metadata fixtures, never copy/checkpoint model weights to workers."""
    import fcntl,subprocess
    from importlib.metadata import version
    from .compiler_identity import compiler_version_text
    import torch
    from .edf_export import export_edf
    kind,specs,root,*extra=request
    region=None;layout=None;value_kind=kind in _VALUE_KINDS
    if kind=='region':
        from .tcl_region import emit_region
        region=emit_region(extra[0])
    elif kind=='layout':
        from .tcl_layout import build_layout
        layout=build_layout(specs[0]['shape'],specs[0]['dtype'],extra[0]['operations'])
    elif extra and not value_kind:raise ValueError('unexpected region payload')
    root=Path(root);index=root/'kernel-index';index.mkdir(parents=True,exist_ok=True)
    sdk_versions={p:version(p) for p in ('torch','furiosa-torch','furiosa-tcc')}
    scope={'kind':kind,'specs':specs,'sources':_compiler_source_identity(kind),
           'sdk':sdk_versions,'compiler':compiler_version_text(sdk_versions)}
    if region is not None:scope['semantic_region']=region.semantic_digest
    if layout is not None:scope['layout_sha256']=sha256(layout.dsl.encode()).hexdigest()
    if value_kind:scope['attributes']=extra[0]
    key=sha256(_json(scope).encode()).hexdigest();receipt=index/(key+'.json')
    with (index/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.exists():
            from .tcl_compiler import _read_metadata
            record, _ = _read_metadata(receipt)
            fields = ('edf_path','edf_sha256','inputs','abi','expected_num_fusion',
                      'compatibility','compiler_identity')
            if (record and all(name in record for name in fields)
                    and isinstance(record['edf_path'],str)
                    and _json(record.get('compile_cache_scope')) == _json(scope)):
                try:
                    raw = Path(record['edf_path']).read_bytes()
                except FileNotFoundError:
                    pass  # Rebuild a removed cache artifact from its trusted recipe.
                else:
                    if sha256(raw).hexdigest()!=record['edf_sha256']:raise ValueError('retained EDF checksum changed')
                    return record|{'compile_reused':True}
            # Preserve incomplete index evidence; source-cache ABI validation still
            # decides whether the actual EDF can be reused without recompilation.
            receipt.rename(receipt.with_suffix(f'.incomplete-{time.time_ns()}.json'))
        def retain_record(record):
            record=record|{'compile_cache_key':key,'compile_cache_scope':scope}
            staged=index/(key+'.'+str(os.getpid())+'.tmp');staged.write_text(_json(record));os.replace(staged,receipt)
            return record|{'compile_reused':bool(record.get('source_cache_reused'))}
        def compile_candidate(call):
            from .edf_export import EDFExportError
            rejected=receipt.with_suffix('.rejected.json')
            if rejected.exists() and os.environ.get('FURYNO5_RETRY_REJECTED') != '1':
                prior=json.loads(rejected.read_text())
                if prior.get('deterministic') and not _budget_stop(prior.get('error','')):
                    raise EDFExportError(prior['code'],f'cached exact-contract rejection for {kind} {specs}: '+prior['error'])
            try:return call()
            except EDFExportError as error:
                if (getattr(error, 'deterministic', False) and not _budget_stop(error)
                        or error.code in ('ABI_ARITY_MISMATCH','ABI_METADATA_MISMATCH')):
                    staged=rejected.with_suffix('.'+str(os.getpid())+'.tmp')
                    staged.write_text(_json({'deterministic':True,'code':error.code,'error':str(error)[-3000:],
                                            'kind':kind,'specs':specs,'attributes':scope.get('attributes')}))
                    os.replace(staged,rejected)
                raise
        if value_kind:
            if kind in _SEMANTIC_COMPILERS:
                from importlib import import_module
                module,function=_SEMANTIC_COMPILERS[kind]
                compile_family=getattr(import_module('.'+module,__package__),function)
                record=compile_candidate(lambda:compile_family(specs,extra[0],artifact_root=root))
            else:
                from .value_kernels import compile_value
                record=compile_candidate(lambda:compile_value(kind,specs,extra[0],artifact_root=root))
            return retain_record(record)
        if layout is not None:
            from .tcl_compiler import compile_source
            base={'inputs':[dict(specs[0],name='p0',kind='user_input',user_index=0)],
                  'outputs':[{'name':'v0','shape':list(layout.output_shape),'dtype':specs[0]['dtype'],'stride':list(layout.output_stride)}],
                  'source_identity':{'kind':'closed-static-layout','source_sha256':scope['layout_sha256']},
                  'tcl_rule':'typed_dense_layout_v1','storage_contract':layout.storage_contract}
            record=compile_candidate(lambda:compile_source(layout.dsl,base,artifact_root=root).contract)
            return retain_record(record)
        if region is not None:
            from .tcl_compiler import compile_source
            from .edf_export import EDFExportError
            def binding(k,i=None):
                return extra[0]['tensors'][k]|{'name':k}|({'user_index':i,'kind':'user_input'} if i is not None else {})
            base={'inputs':[binding(k,i) for i,k in enumerate(region.input_ids)],
                  'outputs':[binding(k) for k in region.output_ids],
                  'source_identity':{'kind':'typed-ssa-region','semantic_sha256':region.semantic_digest},
                  'tcl_rule':'bf16_ssa_region_v1'}
            record=compile_candidate(lambda:compile_source(region.dsl,base,artifact_root=root).contract)
            return retain_record(record)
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
        record=compile_candidate(lambda:export_edf(ep,args,artifact_root=root).contract)
        return retain_record(record)


def _closed_region(groups,outputs,*,extended=False):
    """Fuse an already-qualified closed graph; unusual boundaries keep old rules."""
    from .tcl_region import eligible_group, emit_region
    if len(groups)<2 or len(set(outputs))!=1:return None
    if not all(eligible_group(g,extended=extended) for g in groups):return None
    if not extended and any(
        s['dtype'] != 'bfloat16' or len(s['shape']) > 3
        or g['kind'] in ('add','relu') and len(s['shape']) < 2
        for g in groups for s in (*g['specs'], g['output_spec'])
    ):return None
    produced={g['output'] for g in groups};external=[];specs={}
    for g in groups:
        for name,spec in zip(g['operands'],g['specs']):
            if name not in produced and name not in external:external.append(name)
            contract={k:spec[k] for k in ('shape','dtype','stride')}
            if name in specs and specs[name]!=contract:return None
            specs[name]=contract
        specs[g['output']]={k:g['output_spec'][k] for k in ('shape','dtype','stride')}
    if outputs[0] not in produced:return None
    names={name:f'p{i}' for i,name in enumerate(external)}
    tensors={names[k]:specs[k] for k in external};nodes=[]
    try:
        for g in groups:
            args=[names[k] for k in g['operands']]
            kind=g['kind'];op='linear' if kind.startswith(('linear','batch_linear')) else kind;attrs={}
            if kind in ('pointwise','softmax','rowwise_sum','reduction'):
                from .tcl_region import _region_attrs
                op,attrs=_region_attrs(g) or (g.get('pointwise',{}).get('operation',kind),{})
            out=f'v{len(nodes)}';tensors[out]=specs[g['output']]
            nodes.append({'op':op,'inputs':args,'output':out,**({'attrs':attrs} if attrs else {})})
            if kind.endswith('_relu'):
                rounded=out;out=f'v{len(nodes)}';tensors[out]=specs[g['output']]
                nodes.append({'op':'relu','inputs':[rounded],'output':out})
            names[g['output']]=out
        data={'tensors':tensors,'inputs':[names[k] for k in external],
              'nodes':nodes,'outputs':[names[outputs[0]]]}
        program=emit_region(data)
    except (KeyError,ValueError):return None
    return {'key':program.semantic_digest[:24],'kind':'region','operands':external,
            'specs':[specs[k] for k in external],'output':outputs[0],
            'output_spec':groups[-1]['output_spec'],'region':data,'region_schedule':program.schedule}


def _compile_group(request):
    kind,specs,root,*details=request
    from .edf_export import EDFExportError
    try:
        if kind=='proposal_indices':
            from .proposal_selection import compile_proposal_index_plan
            fragment=compile_proposal_index_plan(specs,details[0],artifact_root=Path(root))
            return {'fragment':fragment,'compatibility':fragment['compatibility'],
                    'compiler_identity':fragment['compiler_identity'],'compile_reused':False}
        if kind in ('rowwise_pointwise','rowwise_sum'):
            from .rowwise_pointwise import compile_rowwise_pointwise
            fragment=compile_rowwise_pointwise(specs,details[0],artifact_root=Path(root),
                                              reduction=kind=='rowwise_sum')
            return {'fragment':fragment,'compatibility':fragment['compatibility'],
                    'compiler_identity':fragment['compiler_identity'],'compile_reused':False}
        if kind!='ordered_norm':return _compile_kernel(request)
        from .research.ordered_layer_norm_plan import build_ordered_layer_norm_plan,compile_ordered_layer_norm_plan
        attrs=details[0] if details else {'epsilon':1e-5}
        if not isinstance(attrs,dict) or set(attrs)!={'epsilon'}:
            raise ValueError('ordered LayerNorm requires its captured epsilon')
        program=build_ordered_layer_norm_plan(specs[0]['shape'],eps=attrs['epsilon'])
        fragment=compile_ordered_layer_norm_plan(program,artifact_root=Path(root))
        return {'fragment':fragment,'compatibility':fragment['compatibility'],
                'compiler_identity':fragment['compiler_identity'],'compile_reused':False}
    except EDFExportError as error:
        inputs=[(spec['shape'],spec['dtype']) for spec in specs]
        wrapped=EDFExportError(error.code,f'{kind} {inputs}: {error}')
        # Split retry needs this flag; cached rejections are deterministic by construction.
        wrapped.deterministic=getattr(error,'deterministic',False) or str(error).startswith('cached exact-contract rejection')
        raise wrapped from error


def _budget_stop(error):
    from .compile_job import TIME_EXCEEDED
    return TIME_EXCEEDED in str(error)


def _compile_groups(groups,artifact_root,compile_workers,*,progress_path=None):
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    import multiprocessing
    from math import prod
    from .fp32_contraction import build_fp32_contraction

    unique={g['key']:g for g in groups}
    def priority(group):
        if group['kind'] == 'fp32_contraction':
            program = build_fp32_contraction(group['specs'], group['fp32_contraction'])
            products = prod(program.shape) * group['specs'][0]['shape'][-1]
            return (0 if program.strategy == 'materialized' else 1, -products)
        return (2, 0)
    ordered = sorted(unique.values(), key=priority)
    # A second host compiling the same plan in reverse fills the shared kernel cache from the other end.
    order=os.environ.get('FURYNO5_COMPILE_ORDER','')
    if order=='reverse':ordered.reverse()
    elif order.startswith('shuffle:'):
        import random;random.Random(order).shuffle(ordered)
    requests=[(g['kind'],g['specs'],str(artifact_root),g[g['kind']]) if g['kind'] in _VALUE_KINDS|{'region','layout','proposal_indices','rowwise_pointwise','rowwise_sum','ordered_norm'}
              else (g['kind'],g['specs'],str(artifact_root)) for g in ordered]
    results = {}
    from .io import write_json
    progress = {'schema':'furyno5.compile-progress.v1', 'status':'compiling',
                'kernels':{g['key']:{'kind':g['kind'],'status':'queued'} for g in ordered}}
    def save():
        if progress_path is not None:write_json(progress_path,progress)
    def update(key,status,record=None,error=None):
        row=progress['kernels'][key];row.update(status=status,updated_unix=time.time())
        if record is not None:row['reused']=bool(record.get('compile_reused'))
        if error is not None:
            row.update(code=getattr(error,'code',type(error).__name__),error=str(error)[-1800:])
        save()
    failure=None
    rejected={}  # deterministic compiler rejections: keep compiling the rest, then split these
    save()
    if len(requests)>1 and compile_workers>1:
        # Submit only the active window. A failed kernel must not leave the
        # remainder of a whole model queued for hours in pool.map().
        with ProcessPoolExecutor(max_workers=min(compile_workers,len(requests)),mp_context=multiprocessing.get_context('spawn')) as pool:
            remaining = iter(zip(ordered, requests))
            active = {}
            def submit_next():
                item = next(remaining, None)
                if item is not None:
                    group, request = item
                    update(group['key'],'running')
                    active[pool.submit(_compile_group, request)] = group['key']
            for _ in range(min(compile_workers, len(requests))):
                submit_next()
            while active:
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                # Check the entire completed batch before admitting new work.
                for future in done:
                    key=active.pop(future)
                    try:
                        results[key]=future.result()
                        update(key,'compiled',record=results[key])
                    except Exception as error:
                        update(key,'failed',error=error)
                        if getattr(error,'deterministic',False):rejected.setdefault(key,error)
                        elif failure is None:failure=error
                if failure is None:
                    for _ in done:submit_next()
    else:
        for group, request in zip(ordered, requests):
            key=group['key'];update(key,'running')
            try:
                results[key]=_compile_group(request)
                update(key,'compiled',record=results[key])
            except Exception as error:
                update(key,'failed',error=error)
                if getattr(error,'deterministic',False):rejected.setdefault(key,error);continue
                failure=error;break
    progress['status']='failed' if failure or rejected else 'compiled'
    for row in progress['kernels'].values():
        if row['status']=='queued':row['status']='not_started'
    save()
    if failure is not None:raise failure
    if rejected:
        error=next(iter(rejected.values()));error.failed_keys=list(rejected)
        error.budget_keys=[k for k,e in rejected.items() if _budget_stop(e)];raise error
    return unique,[results[key] for key in unique]


def export_model(model,example_inputs,output,*,strict=False,**options):
    """Export; when the compiler deterministically rejects kernels, re-plan only
    those nodes in halves, then quarters, then eighths (see split_retry).

    strict=False (default) plans oversized BF16 affine layers as independent
    tiles first. Per-kernel time and memory budgets still govern compile retries.
    strict=True keeps every admitted layer whole however long it compiles (no compile budgets);
    only rule-check rejections and real compiler rejections cause splits.
    """
    import os
    # Whole-graph compilation (coarse_export.build_whole) is the default route. This per-kernel
    # planner is for fixing a suspect region or local performance measurement, so it is opt-in.
    if not options.get('preflight_only') and not options.pop('per_kernel',False) \
            and os.environ.get('FURYNO5_ALLOW_PER_KERNEL')!='1':
        raise RuntimeError('export_model compiles per kernel (legacy). Use furyno5.coarse_export.build_whole '
                           'for whole-graph compilation; for a local fix check or performance measurement pass '
                           'per_kernel=True or set FURYNO5_ALLOW_PER_KERNEL=1. preflight_only=True needs neither.')
    options.pop('per_kernel',None)
    if strict:
        saved={k:os.environ.get(k) for k in ('FURYNO5_COMPILE_SPLIT_S','FURYNO5_COMPILE_MEM_BYTES')}
        os.environ.update(FURYNO5_COMPILE_SPLIT_S='0',FURYNO5_COMPILE_MEM_BYTES='0')
        try:
            options['_split_large_layers']=False
            result=_export_model_retrying(model,example_inputs,output,**options)
        finally:
            for k,v in saved.items():
                if v is None:os.environ.pop(k,None)
                else:os.environ[k]=v
        if isinstance(result,dict):result['strict']=True
        return result
    return _export_model_retrying(model,example_inputs,output,**options)


def _export_model_retrying(model,example_inputs,output,**options):
    if 'split_levels' in options:return _export_model_once(model,example_inputs,output,**options)
    levels={};work=Path(output).absolute();work=work.parent/(work.name+'.plan')
    saved_budget=os.environ.get('FURYNO5_COMPILE_SPLIT_S')
    try:return _retry_levels(model,example_inputs,output,levels,work,**options)
    finally:
        if saved_budget is None:os.environ.pop('FURYNO5_COMPILE_SPLIT_S',None)
        else:os.environ['FURYNO5_COMPILE_SPLIT_S']=saved_budget


def _retry_levels(model,example_inputs,output,levels,work,**options):
    import shutil
    from .edf_export import EDFExportError
    from .split_retry import MAX_LEVEL
    while True:
        try:
            result=_export_model_once(model,example_inputs,output,split_levels=dict(levels),**options)
        except EDFExportError as error:
            layers=getattr(error,'layer_candidates',None) or []
            layer_splits=options.setdefault('layer_splits',{})
            grow=[k for k,top in layers if layer_splits.get(k,0)<top]
            if grow:
                # A layer the rule check or the compiler rejects is split and planned again;
                # admitted layers stay whole. Exhausted layers fall through to split retry.
                for k in grow:layer_splits[k]=layer_splits.get(k,0)+1
                print(json.dumps({'furyno5_layer_split':layer_splits}),flush=True)
                shutil.rmtree(work)
                continue
            failed=getattr(error,'failed_nodes',None)
            if not failed:raise
            whole=set(getattr(error,'whole_nodes',()))
            if whole and os.environ.get('FURYNO5_COMPILE_SPLIT_S')!='0':
                # The split time budget is a scheduling choice, not a compiler verdict: a kernel it
                # stopped that has no exact split rule (pointwise, layout copy) compiles whole, unbounded.
                os.environ['FURYNO5_COMPILE_SPLIT_S']='0'
                failed=[name for name in failed if name not in whole]
                print(json.dumps({'furyno5_unbounded_compile':sorted(whole)}),flush=True)
            for name in failed:
                levels[name]=levels.get(name,0)+1
                if levels[name]>MAX_LEVEL:raise
            print(json.dumps({'furyno5_split_retry':levels}),flush=True)
            shutil.rmtree(work)
            continue
        if levels and isinstance(result,dict):result['split_levels']=levels
        if options.get('layer_splits') and isinstance(result,dict):result['layer_splits']=options['layer_splits']
        return result


def _export_model_once(model,example_inputs,output,*,source_metadata=None,artifact_root=None,
                 state_inputs=None,state_updates=None,user_output_indices=None,compile_workers=4,preflight_only=False,
                 output_layout='preserve',preserve_layer_norm=False,ordered_layer_norm=False,
                 confidence_features=False,fp32_tile_mib=128,lower_fp32_group_norm=False,stable_topk=False,prepared_validator=None,
                 split_levels=None,original_checkpoint=None,layer_splits=None,
                 region_fusion='whole',region_compile_limit=8,_split_large_layers=True):
    """Generate one declarative plan from frozen Torch graphs, compile and package.

    state_inputs maps positional input indices to stable state IDs; state_updates
    maps those IDs to flat output indices. State tensors start at zero on device.
    Model-level context length is not inferred from these tensor annotations.
    preflight_only writes admission diagnostics without compiling, packaging or
    loading the NPU. Admission is not numerical/runtime qualification.
    output_layout='contiguous' opts into value-preserving copies of channels-last
    and proven static BF16/FP32 view outputs to contiguous strides for stateless exports.
    preserve_layer_norm retains native ATen semantics. The planner still needs
    a qualified device rule for every preserved operator.
    ordered_layer_norm opts into the fixture-qualified finite FP32 staged recipe.
    confidence_features opts into the finite FP32 confidence feature recipe.
    fp32_tile_mib tightens the planning budget for FP32 Linear, attention
    and spatial mask projection.
    lower_fp32_group_norm opts into the static two-pass FP32 GroupNorm recipe.
    stable_topk opts into smaller row indices first when proposal scores tie.
    region_fusion='partial' discovers and compiles bounded ATen-derived regions.
    'pointwise' restricts trials to arithmetic chains without contractions;
    'whole' retains the existing policy and 'off' is a paired-test baseline.
    region_compile_limit bounds the number of different candidate compilations.
    """
    import torch
    from fxbx import ExecutionFXB  # Resolve the matching consumer before expensive work.
    from furyno5.fxb_export.execution_fxb import export_execution_plan
    from .graph_capture import capture_for_export,canonicalize_contiguous_outputs,materialize_value_inputs
    from .graph_layout import collect_layout
    from .nearest_resize import (TARGETS as NEAREST, lower_channels_last_nearest_resize,
                                 lower_large_nearest_resize, nearest_resize_request)
    from .tcl_layout import _strides
    from .vision_normalization import normalize_vision_inference
    from .edf_export import bind_exported,_tensor,EDFExportError
    from .aten import lower_aten_node
    if region_fusion not in ('off','whole','pointwise','partial'):
        raise ValueError('region_fusion must be off, whole, pointwise or partial')
    if type(region_compile_limit) is not int or not 1<=region_compile_limit<=32:
        raise ValueError('region_compile_limit must be 1..32')
    if type(preflight_only) is not bool:raise ValueError('preflight_only must be bool')
    if type(ordered_layer_norm) is not bool or ordered_layer_norm and not preserve_layer_norm:
        raise ValueError('ordered_layer_norm requires preserve_layer_norm=True')
    if type(confidence_features) is not bool:raise ValueError('confidence_features must be bool')
    if type(lower_fp32_group_norm) is not bool:raise ValueError('lower_fp32_group_norm must be bool')
    if type(stable_topk) is not bool:raise ValueError('stable_topk must be bool')
    if type(compile_workers)!=int or not 1<=compile_workers<=8:raise ValueError('compile_workers must be 1..8')
    if type(fp32_tile_mib) is not int or not 1<=fp32_tile_mib<=128:
        raise ValueError('fp32_tile_mib must be an integer in 1..128')
    if type(output_layout) is not str or output_layout not in ('preserve','contiguous'):
        raise ValueError('output_layout must be preserve or contiguous')
    if output_layout=='contiguous' and (state_inputs or state_updates):
        raise ValueError('contiguous output layout requires a stateless export')
    output=Path(output).absolute()
    if output.suffix not in ('.fxbx', '.fxb'):raise ValueError('native export output must end in .fxbx or .fxb')
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    work=output.parent/(output.name+'.plan');work.mkdir(parents=True,exist_ok=False)
    artifact_root=Path(artifact_root or os.environ.get('FURYNO5_ARTIFACT_ROOT',Path.home()/'.local/share/furyno5/artifacts'))
    started=time.perf_counter()
    ep=capture_for_export(model,tuple(example_inputs),preserve_layer_norm=preserve_layer_norm)
    output_boundaries = (getattr(ExecutionFXB, 'supports_output_boundaries', False)
                         and not (state_inputs or state_updates) and user_output_indices is None)
    if getattr(ExecutionFXB, 'supports_zero_input_kernels', False):
        from .graph_capture import _eval_dropout
        ep=_eval_dropout(ep, include_native_mask=True)
    normalized=normalize_vision_inference(ep,native_layer_norm=not preserve_layer_norm,empty_outputs=output_boundaries)
    if normalized is not ep:
        ep=materialize_value_inputs(normalized)
    from .pooling_rules import lower_padded_average_pool
    lower_padded_average_pool(ep)
    applied_layer_splits=[]
    if layer_splits:
        from .layer_split import split_layers
        applied_layer_splits=split_layers(ep,layer_splits)
        if applied_layer_splits:ep=materialize_value_inputs(ep)
    from .graph_affine_activation import lower_affine_activation
    from .bounded_pointwise import lower_large_pointwise
    from .fp32_contraction import (lower_fp32_linears,lower_oversized_fp32_batches,
                                   lower_materialized_fp32_contractions)
    from .graph_output_contractions import lower_mask_projections,lower_short_ordered_norms
    from .group_norm import lower_group_norm
    from .spatial_convolution import lower_bounded_spatial_convolutions
    from .exact_scalar_division import lower_exact_scalar_division
    from .exact_scalar_division import fold_scalar_tensor_operands
    scalar_divisions=fold_scalar_tensor_operands(ep)+lower_exact_scalar_division(ep)
    from .extrema_reduction import normalize_rank_axes
    if normalize_rank_axes(ep):ep=materialize_value_inputs(ep)
    affine_activations=lower_affine_activation(ep)
    from .spatial_convolution import (lower_large_pointwise_convolutions,split_narrow_bf16_conv_padding,
                                      widen_unrouted_bf16_convolutions)
    padded_convolutions=split_narrow_bf16_conv_padding(ep)
    pointwise_convolutions=lower_large_pointwise_convolutions(ep)
    widened_convolutions=widen_unrouted_bf16_convolutions(ep)
    spatial_convolutions=pointwise_convolutions+lower_bounded_spatial_convolutions(ep)
    if spatial_convolutions or padded_convolutions or widened_convolutions:
        ep=materialize_value_inputs(ep)
    nearest_resizes=lower_channels_last_nearest_resize(ep)+lower_large_nearest_resize(ep)
    from .spatial_sampling import lower_large_spatial_resize
    spatial_resizes=lower_large_spatial_resize(ep)
    group_norms=lower_group_norm(ep, native_only=not lower_fp32_group_norm)
    mask_projections=lower_mask_projections(ep,working_set_bytes=fp32_tile_mib<<20)
    if any((affine_activations,nearest_resizes,spatial_resizes,group_norms,mask_projections)):
        ep=materialize_value_inputs(ep)
    short_ordered_norms=lower_short_ordered_norms(ep) if ordered_layer_norm else []
    from .split_retry import BF16_COMPILE_PRODUCTS, lower_large_bf16_linears, region_contraction_products
    bf16_linear_tiles=lower_large_bf16_linears(ep,skip=split_levels or ()) if _split_large_layers else []
    fp32_linears=lower_fp32_linears(ep,working_set_bytes=fp32_tile_mib<<20)
    pointwise_slabs=lower_large_pointwise(ep)
    fp32_batches=lower_oversized_fp32_batches(ep)
    if any((short_ordered_norms,bf16_linear_tiles,fp32_linears,pointwise_slabs,fp32_batches)):
        ep=materialize_value_inputs(ep)
    if split_levels:
        from .split_retry import split_failed_nodes
        if split_failed_nodes(ep,split_levels):ep=materialize_value_inputs(ep)
    from .mask_predicate import materialize_cross_comparisons,materialize_pair_broadcasts
    cross_comparisons=materialize_cross_comparisons(ep)
    angle_broadcasts=materialize_pair_broadcasts(ep,lambda node: str(node.target)=='aten.atan2.default')
    from .graph_layout import align_atan2_slabs
    angle_slabs=align_atan2_slabs(ep)
    if output_layout=='contiguous':ep,layout_changes=canonicalize_contiguous_outputs(ep)
    return_values=[]
    bag_offsets=set()
    zeroed_returns=getattr(ExecutionFXB,'supports_zeroed_output_returns',False)
    if output_boundaries:
        from .output_boundaries import prepare_output_boundaries,prepare_compact_indices
        if zeroed_returns and getattr(ExecutionFXB,'supports_checked_int64_indices',False):
            from .embedding_bag_rules import lower_single_embedding_bag
            bag_offsets=lower_single_embedding_bag(ep)
        if getattr(ExecutionFXB,'supports_compact_index_outputs',False):
            ep,return_values=prepare_compact_indices(ep)
        if not return_values and getattr(ExecutionFXB,'supports_complex_views',False):
            from .fft_rules import prepare_fft_return
            ep,return_values=prepare_fft_return(ep)
        if not return_values:
            ep,return_values=prepare_output_boundaries(ep,
                allow_writeback=getattr(ExecutionFXB,'supports_output_writeback',False),allow_zeroed=zeroed_returns)
    compact_surfaces={record[key] for record in return_values if record['kind']=='compact_indices'
                      for key in ('source','count')}
    complex_surfaces={record['source'] for record in return_values if record['kind']=='complex_view'}
    capture_s=time.perf_counter()-started
    from .operator_catalog import inventory
    operator_inventory=inventory(ep)
    (work/'operator-inventory.json').write_text(_json(operator_inventory))
    preflight={'nodes':len(list(ep.graph.nodes)),
               'op_counts':dict(Counter(str(n.target) for n in ep.graph.nodes if n.op=='call_function')),
               'capture_s':capture_s,'npu_execution':'not_run','preserve_layer_norm':preserve_layer_norm,
               'fp32_tile_mib':fp32_tile_mib,
               'consumer_capabilities':{name:bool(getattr(ExecutionFXB,name,False)) for name in
                   ('supports_zero_input_kernels','supports_frozen_buffer_guards')}}
    if angle_broadcasts:preflight['angle_broadcasts']=angle_broadcasts
    if angle_slabs:preflight['aligned_angle_slabs']=angle_slabs
    if affine_activations:
        preflight['affine_activations']=affine_activations
    if spatial_convolutions:
        preflight['spatial_convolutions']=spatial_convolutions
    if widened_convolutions:
        preflight['widened_convolutions']=widened_convolutions
    if padded_convolutions:
        preflight['padded_convolutions']=padded_convolutions
    if nearest_resizes:
        preflight['nearest_resizes']=nearest_resizes
    if mask_projections:
        preflight['mask_projections']=mask_projections
    if short_ordered_norms:
        preflight['short_ordered_norms']=short_ordered_norms
    if group_norms:
        preflight['group_norms']=group_norms
    if scalar_divisions:
        preflight['exact_scalar_divisions']=len(scalar_divisions)
    if cross_comparisons:
        preflight['materialized_cross_comparisons']=cross_comparisons
    if pointwise_slabs:
        preflight['pointwise_slabs']=pointwise_slabs
    if spatial_resizes:
        preflight['spatial_resizes']=spatial_resizes
    if fp32_linears:
        preflight['fp32_linears']=fp32_linears
    if bf16_linear_tiles:
        preflight['bf16_linear_tiles']=bf16_linear_tiles
    if fp32_batches:
        preflight['fp32_batches']=fp32_batches
    if applied_layer_splits:
        preflight['layer_splits']=applied_layer_splits
    if output_layout=='contiguous':
        preflight['output_layout']={'policy':output_layout,'copies':layout_changes}
    if return_values:
        preflight['return_descriptors'] = dict(Counter(record['kind'] for record in return_values))
    try:binding=bind_exported(ep,tuple(example_inputs),allow_empty_outputs=bool(return_values))
    except EDFExportError as exc:
        (work/'preflight.json').write_text(_json(preflight|{'status':'blocked','code':exc.code,'error':str(exc)[:1000]}))
        raise
    if output_layout=='contiguous':
        binding.contract['source_identity']['output_layout']=preflight['output_layout']
    if any(x.requires_grad for x in binding.runtime_args):raise EDFExportError('AUTOGRAD_UNSUPPORTED','freeze model and inputs first')
    from .static_sdpa import lower_decoder_attention,lower_static_sdpa
    preflight['decoder_attention']=lower_decoder_attention(ep,working_set_bytes=fp32_tile_mib<<20)
    if 'aten.scaled_dot_product_attention.default' in preflight['op_counts']:
        preflight['static_sdpa']=lower_static_sdpa(ep,binding,working_set_bytes=fp32_tile_mib<<20)
    preflight['materialized_fp32_contractions']=lower_materialized_fp32_contractions(ep)
    late_splits=[]
    if split_levels:
        # Attention lowering above creates new nodes; split the rejected ones among them too.
        from .split_retry import split_failed_nodes
        late_splits=split_failed_nodes(ep,split_levels)
    if (preflight['decoder_attention'] or preflight.get('static_sdpa')
            or preflight['materialized_fp32_contractions'] or late_splits):
        ep=materialize_value_inputs(ep)
        binding=bind_exported(ep,tuple(example_inputs),allow_empty_outputs=bool(return_values))
        if output_layout=='contiguous':
            binding.contract['source_identity']['output_layout']=preflight['output_layout']
        operator_inventory=inventory(ep)
        preflight['lowered_op_counts']=dict(Counter(
            str(n.target) for n in ep.graph.nodes if n.op=='call_function'))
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
    if ((not visible and not return_values) or any(type(i)!=int or not 0<=i<output_count for i in visible)
            or len(set(visible))!=len(visible)):
        raise ValueError('declare unique valid user-visible outputs')
    names={n.name:n.name for n in ep.graph.nodes if n.op=='placeholder'};states={}
    for i,state in state_inputs.items():
        if not isinstance(state,str) or not state or state in {n.name for n in ep.graph.nodes}:raise ValueError('state ID collides with graph tensor')
        old=user[i]['name'];spec=tensors.pop(old);spec.update(kind='state',initial='zeros');tensors[state]=spec;names[old]=state;names[state]=state;states[state]=spec

    def bound_layout_spec(operand, captured=None):
        """Use the producer's physical stride after proving the same indexing."""
        if captured is None:
            captured=_tensor(operand.meta['val'],operand.name)
        bound=tensors[names[operand.name]]
        shape,left,right=captured['shape'],captured['stride'],bound['stride']
        if (shape != bound['shape'] or captured['dtype'] != bound['dtype']
                or len(left) != len(right)
                or any(n != 1 and a != b for n,a,b in zip(shape,left,right))):
            raise ValueError('captured layout differs from its bound tensor contract')
        return {k:bound[k] for k in ('shape','dtype','stride')}

    from .graph_rope import collect_partial_rope
    rope_records,consumed=collect_partial_rope(ep.graph)
    consumed.update(node.args[0] for node in ep.graph.nodes if node.name in complex_surfaces)
    from .attention_mask import collect_attention_masks
    mask_records,mask_consumed=collect_attention_masks(ep.graph)
    consumed.update(mask_consumed)
    from .structured_matrix import TARGETS as STRUCTURED,structured_request,build_structured,numeric_masked_fill_request
    from .row_gather import (advanced_index_request, checked_index_spec, element_gather_request,
                             exclusive_int32_index_source, index_select_request, row_gather_request)
    checked_int64 = getattr(ExecutionFXB, 'supports_checked_int64_indices', False)
    for node in ep.graph.nodes:
        if node.name in bag_offsets:
            tensors[node.name]=checked_index_spec(node,tensors[node.name],set(),1,supports_int64=checked_int64)
    confidence_records,confidence_consumed={},set()
    if confidence_features:
        from .graph_confidence import collect_confidence_features
        confidence_records,confidence_consumed=collect_confidence_features(ep.graph)
    structured_records={}
    row_gathers={}
    indexed_updates={}
    lookup_indices={}
    proposal_indices={}
    if stable_topk and getattr(ExecutionFXB,'supports_zero_input_kernels',False):
        from .proposal_selection import collect_proposal_indices
        proposal_indices,internal_gathers,internal_nodes=collect_proposal_indices(ep.graph)
        row_gathers.update(internal_gathers)
        consumed.update(internal_nodes)
    lookup_requests = {
        'aten.gather.default': (row_gather_request, element_gather_request),
        'aten.index.Tensor': (advanced_index_request,),
        'aten.index_select.default': (index_select_request,),
    }
    from .indexed_updates import TARGETS as INDEXED_UPDATES, request as indexed_update_request, build as build_indexed_update
    for node in ep.graph.nodes:
        if node in row_gathers:continue
        target = str(node.target) if node.op == 'call_function' else None
        if target in INDEXED_UPDATES:
            try:
                operands, attrs = indexed_update_request(node)
                base, index = operands[:2]
                checked = None
                if not attrs.get('mask'):
                    original = tensors[names[index.name]]
                    extent = base.meta['val'].shape[attrs['dim']]
                    checked = checked_index_spec(index, original, {node}, extent,
                                                 wrap_negative=attrs['vector'], supports_int64=checked_int64)
                specs = [_tensor(operand.meta['val'],operand.name) for operand in operands]
                if checked is not None:specs[1]['dtype'] = checked['dtype']
                specs = [{k:s[k] for k in ('shape','dtype','stride')} for s in specs]
                program = build_indexed_update(specs,attrs)
                result = _tensor(node.meta['val'],node.name)
                if (tuple(result['shape']),tuple(result['stride']),result['dtype']) != (
                    program.shape,program.output_stride,program.dtype):
                    raise ValueError('indexed update result differs from its captured ABI')
            except (ValueError, KeyError, IndexError, TypeError, RuntimeError):
                pass
            else:
                if checked is not None:tensors[names[index.name]] = checked
                indexed_updates[node] = (operands,attrs,specs,result)
            continue
        for request in lookup_requests.get(target, ()):
            try:
                operands, attrs, index_nodes = request(node)
                index = operands[1]
                name = names[index.name]
                rows = operands[0].meta['val'].shape[attrs.get('dim', -2)]
                spec = checked_index_spec(index, tensors[name], index_nodes | {node}, rows,
                                          clamp_zero=attrs.get('clamp_zero', False),
                                          wrap_negative=attrs.get('wrap_negative', False),
                                          supports_int64=checked_int64)
            except (ValueError, KeyError):
                continue
            tensors[name] = spec
            row_gathers[node] = (operands, attrs)
            consumed.update(index_nodes)
            break
        if node in row_gathers:
            continue
        if target in ('aten.embedding.default', 'aten.index_select.default'):
            position = 1 if target == 'aten.embedding.default' else 2
            if len(node.args) > position:
                index = node.args[position]
                source = exclusive_int32_index_source(index, node)
                if source is not None and source.name in names and tensors[names[source.name]]['kind'] in (
                        'user_input', 'parameter', 'buffer'):
                    lookup_indices[node] = source
                    consumed.add(index)
        if target in ('aten.gather.default', 'aten.index.Tensor'):
            continue
        if node.op!='call_function' or str(node.target) not in STRUCTURED:continue
        try:operands,attrs,static_nodes=structured_request(node)
        except (ValueError,KeyError,EDFExportError):
            if str(node.target)!='aten.masked_fill.Scalar':continue
            try:operands,attrs,static_nodes=numeric_masked_fill_request(node)
            except (ValueError,KeyError,EDFExportError):continue
        structured_records[node]=(operands,attrs)
        consumed.update(static_nodes)
    consumed.update(confidence_consumed)
    # A mask cast can be shared between a score mask and its confidence reduction.
    # Remove the conversion once both regions have claimed all of its consumers.
    for node in confidence_records:
        _,keep=confidence_records[node][0]
        for cast in keep.users:
            if (str(cast.target) in ('aten.to.dtype','aten._to_copy.default')
                    and getattr(cast.meta.get('val'),'dtype',None)==torch.bool
                    and set(cast.users)<=consumed):
                consumed.add(cast)
    from .static_values import collect_static_values
    from .prepared_constants import (causal_bias_request,canonical_constant,metadata_full_request,
                                     metadata_only_zero_slices,METADATA_FULL_TARGETS)
    from .bounded_trig import TARGETS as TRIG,collect_bounded_trig,build_bounded_trig
    has_trig=any(n.op=='call_function' and str(n.target) in TRIG for n in ep.graph.nodes)
    static_values,static_provenance=collect_static_values(
        ep,binding,with_provenance=True,include_buffer_leaves=has_trig)
    from .mask_predicate import (collect_mask_predicates,build_mask_predicate,
                                 integer_scalar_request,build_integer_scalar_bitwise)
    predicate_records,predicate_consumed=collect_mask_predicates(
        ep.graph,set(structured_records)|set(mask_records)|consumed,
        static_provenance=static_provenance)
    consumed.update(predicate_consumed)
    static_nodes={n for n in ep.graph.nodes if n.op=='call_function' and n.name in static_provenance}
    prepared={};buffer_guards={};consumer_deferrals=Counter()
    trig_records=collect_bounded_trig(ep,binding,static_values=static_values,static_provenance=static_provenance) if has_trig else {}
    for node,record in list(trig_records.items()):
        guards=record['frozen_buffer_guards']
        if guards and not getattr(ExecutionFXB,'supports_frozen_buffer_guards',False):
            consumer_deferrals['supports_frozen_buffer_guards']+=1
            del trig_records[node]
            continue
        _merge_buffer_guards(buffer_guards,guards)
    for node in reversed(list(ep.graph.nodes)):
        if node not in static_nodes or node in consumed or node in mask_records:continue
        if node.name not in static_values:
            if set(node.users)<=consumed|set(prepared)|set(mask_records):
                consumed.add(node)
            continue
        if not getattr(ExecutionFXB,'supports_zero_input_kernels',False):
            consumer_deferrals['supports_zero_input_kernels']+=1;continue
        if str(node.target)=='aten.arange.default' and any(u.op=='output' for u in node.users):
            continue  # Keep the already qualified standalone iota route.
        users=set(node.users)-consumed-set(prepared)-set(mask_records)
        if not users:
            consumed.add(node)
            continue
        value=static_values[node.name]
        # Exact small static index narrowing is a compilation specialization,
        # never a runtime int64->int32 cast or a floating-point conversion.
        index_only=all(str(u.target) in ('aten.embedding.default','aten.index_select.default','aten.index.Tensor') for u in users)
        if index_only and value.dtype==torch.int64 and value.numel() and value.min().item()>=-(2**31) and value.max().item()<2**31:
            value=value.to(torch.int32)
        try:attrs=canonical_constant(value,allow_literal=True)
        except ValueError:continue
        dependencies=static_provenance[node.name]['buffer_dependencies']
        if dependencies and not getattr(ExecutionFXB,'supports_frozen_buffer_guards',False):
            consumer_deferrals['supports_frozen_buffer_guards']+=1
            continue
        prepared[node]=dict(value=value,attributes=attrs)
        _merge_buffer_guards(buffer_guards,dependencies)
    metadata_constructors=0
    causal_biases=0
    for node in ep.graph.nodes:
        if node in consumed or node in prepared or node in structured_records:continue
        if node.op!='call_function':continue
        if str(node.target) in METADATA_FULL_TARGETS:
            try:attrs=metadata_full_request(node)
            except ValueError:continue
        else:
            attrs=causal_bias_request(node,static_values,static_provenance)
            if attrs is None:continue
        if not getattr(ExecutionFXB,'supports_zero_input_kernels',False):
            consumer_deferrals['supports_zero_input_kernels']+=1;continue
        prepared[node]={'value':None,'attributes':attrs}
        if attrs['mode']=='causal_bias':causal_biases+=1
        else:metadata_constructors+=1
    consumed.update(metadata_only_zero_slices(ep.graph, prepared))
    # Drop only constant ancestors whose every use is already represented.
    for node in reversed(list(ep.graph.nodes)):
        if node in static_nodes and node not in prepared and set(node.users)<=consumed|set(prepared)|set(mask_records):
            consumed.add(node)
    preflight['static_preparation']={'constants':len(prepared),'frozen_buffer_guards':len(buffer_guards),
        'metadata_only_constructors':metadata_constructors,'causal_biases':causal_biases,
        'consumer_capability_deferrals':dict(consumer_deferrals),
        'scope':'compile-time constants; not NPU compute coverage'}
    preflight['bounded_trig']={'proved_nodes':len(trig_records),'scope':'static or graph-bounded FP32 phases; ancestors still require executable rules'}
    groups=[];gaps=[];value_aliases=[];widened_index_returns=set()
    ordered_regions=0
    from .rowwise_pointwise import rowwise_geometry
    for node in ep.graph.nodes:
        if node.op!='call_function' or node in consumed:continue
        last=node;kind=None
        try:
            target=str(node.target)
            if ordered_layer_norm and target in ('aten.layer_norm.default','aten.native_layer_norm.default'):
                if not getattr(ExecutionFXB,'supports_zero_input_kernels',False):
                    raise ValueError('ordered LayerNorm needs zero-input EDF support')
                from .research.ordered_layer_norm_plan import ordered_layer_norm_request
                operands,program,aliases=ordered_layer_norm_request(node)
                specs=[bound_layout_spec(operand) for operand in operands]
                outputs=[f'ln{ordered_regions:x}:{i}' for i in range(len(program.outputs))]
                for alias,index in aliases.items():
                    names[alias.name]=outputs[index]
                    if alias is not node:consumed.add(alias)
                for name,local in zip(outputs,program.outputs):
                    tensors[name]=program.tensors[local]
                    names[name]=name
                attrs={'epsilon':program.epsilon}
                key=sha256(_json({'kind':'ordered_norm','specs':specs,'attributes':attrs}).encode()).hexdigest()[:24]
                groups.append({'key':key,'kind':'ordered_norm','specs':specs,'ordered_norm':attrs,
                    'operands':[v.name for v in operands],'output':outputs[0],'outputs':outputs,
                    'scope':f'ln{ordered_regions:x}','steps':len(program.steps)})
                ordered_regions+=1
                continue
            if _bind_value_alias(node,names,tensors,prepared):
                value_aliases.append(node.name)
                continue
            if node in confidence_records:
                operands,specs,result=confidence_records[node]
                attrs={}
                signature={'kind':'confidence_features','specs':specs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'confidence_features','confidence_features':attrs,
                    'operands':[v.name for v in operands],'specs':specs,
                    'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name]=node.name
                continue
            if node in row_gathers:
                operands,attrs=row_gathers[node]
                bound=[tensors[names[v.name]] for v in operands]
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in bound]
                result=_tensor(node.meta['val'],node.name)
                signature={'kind':'row_gather','specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'row_gather','row_gather':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name]=node.name
                continue
            if node in indexed_updates:
                operands,attrs,specs,result=indexed_updates[node]
                signature={'kind':'indexed_update','specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'indexed_update','indexed_update':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name]=node.name
                continue
            if node.name in compact_surfaces:
                from .compact_indices import build as build_compact
                operand=node.args[0];specs=[bound_layout_spec(operand)]
                attrs={'mode':'coordinates' if target=='aten.nonzero_static.default' else 'count'}
                program=build_compact(specs,attrs)
                result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!='int64':
                    raise ValueError('compact index output contract differs')
                result['dtype']=program.dtype
                kind='compact_indices';signature={'kind':kind,'specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':kind,kind:attrs,'operands':[operand.name],'specs':specs,
                    'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name]=node.name
                continue
            if node.name in complex_surfaces:
                from .fft_rules import fft_attributes,geometry
                operand,attrs=fft_attributes(node.args[0]);specs=[bound_layout_spec(operand)]
                _,shape=geometry(specs[0],attrs)
                result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=shape or result['dtype']!='float32':
                    raise ValueError('real FFT physical output contract differs')
                kind='real_fft';signature={'kind':kind,'specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':kind,kind:attrs,'operands':[operand.name],'specs':specs,
                    'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name]=node.name
                continue
            scalar_integer = integer_scalar_request(node)
            if scalar_integer is not None:
                operand=node.args[0];specs=[bound_layout_spec(operand)]
                program=build_integer_scalar_bitwise(specs,scalar_integer)
                result=_tensor(node.meta['val'],node.name)
                widen=specs[0]['dtype']=='bool'
                if widen and (not output_boundaries or not node.users or any(user.op!='output' for user in node.users)):
                    raise ValueError('promoted boolean bitwise requires an int64 CPU return')
                if (tuple(result['shape'])!=program.shape or result['dtype']!=('int64' if widen else program.dtype)
                        or tuple(result['stride'])!=_strides(program.shape)):
                    raise ValueError('scalar bitwise output contract differs')
                result['dtype']=program.dtype
                kind='mask_predicate';signature={'kind':kind,'specs':specs,'attrs':scalar_integer}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':kind,kind:scalar_integer,'operands':[operand.name],'specs':specs,
                    'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name]=node.name
                if widen:widened_index_returns.add(node.name)
                continue
            if node in prepared:
                attrs=prepared[node]['attributes']
                result={'name':node.name,'shape':list(attrs['shape']),'stride':list(_strides(attrs['shape'])),
                        'dtype':attrs['dtype']}
                signature={'kind':'prepared_constant','attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':'prepared_constant',
                    'prepared_constant':attrs,'operands':[],'specs':[],'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if node in proposal_indices:
                operands,attrs=proposal_indices[node]
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in
                       (_tensor(v.meta['val'],v.name) for v in operands)]
                shape=[1,attrs['k']]
                result={'name':node.name,'shape':shape,'dtype':'int32','stride':list(_strides(shape))}
                signature={'kind':'proposal_indices','specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'proposal_indices','proposal_indices':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'outputs':[node.name],'output_spec':result,'scope':node.name})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if node in structured_records or node in predicate_records:
                if node in predicate_records:
                    operands,attrs=predicate_records[node]
                    kind,builder='mask_predicate',build_mask_predicate
                else:
                    operands,attrs=structured_records[node]
                    kind,builder='structured_matrix',build_structured
                if not operands and not getattr(ExecutionFXB,'supports_zero_input_kernels',False):
                    raise ValueError('matching fxbX consumer needs zero-input EDF support')
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                program=builder(specs,attrs);result=_tensor(node.meta['val'],node.name)
                if (tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype
                        or kind=='mask_predicate' and tuple(result['stride'])!=_strides(program.shape)):
                    raise ValueError('structured output contract differs')
                signature={'kind':kind,'specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':kind,kind:attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if (target in TRIG or target=='aten.tan.default') and len(node.args)==1 and not node.kwargs:
                record=trig_records.get(node)
                operands=[node.args[0]]
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                if record is None:
                    from .fp32_trig import trig_geometry
                    kind='fp32_trig';attrs={'operation':TRIG.get(target,'tan')}
                    shape=trig_geometry(specs,attrs)
                else:
                    kind='bounded_trig';attrs=record['attributes']
                    shape=build_bounded_trig(specs,attrs).shape
                result=_tensor(node.meta['val'],node.name)
                if (tuple(result['shape'])!=shape or result['dtype']!='float32'
                        or tuple(result['stride'])!=_strides(shape)):
                    raise ValueError('trig output contract differs')
                signature={'kind':kind,'specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':kind,kind:attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if node in mask_records:
                r=mask_records[node];specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in r['specs']]
                signature={'kind':'attention_mask','specs':specs,'attrs':r['attributes']}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':'attention_mask',
                    'attention_mask':r['attributes'],'operands':[v.name for v in r['operands']],
                    'specs':specs,'output':node.name,'output_spec':r['output_spec']})
                tensors[node.name]={k:v for k,v in r['output_spec'].items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if node in rope_records:
                r=rope_records[node];specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in r['specs']]
                signature={'kind':'partial_rope','specs':specs};key=sha256(_json(signature).encode()).hexdigest()[:24]
                groups.append({'key':key,'kind':'partial_rope','partial_rope':{},'operands':[v.name for v in r['operands']],
                    'specs':specs,'output':node.name,'output_spec':r['output_spec']})
                tensors[node.name]={k:v for k,v in r['output_spec'].items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if target=='aten.arange.default':
                if not getattr(ExecutionFXB,'supports_zero_input_kernels',False):raise ValueError('matching fxbX consumer needs zero-input EDF support')
                if len(node.args)!=1 or type(node.args[0]) is not int or not 0<node.args[0]<=1048576:raise ValueError('arange requires a positive bounded static end')
                if set(node.kwargs)-{'dtype','device','layout','pin_memory'} or node.kwargs.get('pin_memory') not in (None,False) or node.kwargs.get('layout',torch.strided)!=torch.strided:raise ValueError('unqualified arange attributes')
                result=_tensor(node.meta['val'],node.name);attrs={'length':node.args[0],'dtype':result['dtype']}
                if result['dtype'] not in ('int32','int64') or result['shape']!=[node.args[0]]:raise ValueError('arange supports exact int32/int64 unit-step outputs')
                key=sha256(_json({'kind':'iota','attrs':attrs}).encode()).hexdigest()[:24]
                groups.append({'key':key,'kind':'iota','iota':attrs,'operands':[],'specs':[],'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if (target=='aten.conv2d.default'
                    or target=='aten.convolution.default' and node.args
                    and getattr(getattr(node.args[0],'meta',{}).get('val'),'ndim',None)==4):
                from .tcl_conv2d import conv2d_request,conv2d_geometry,fp32_patch_steps
                operands,attrs=conv2d_request(node)
                specs=[{k:s[k] for k in ('shape','dtype','stride')}
                       for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                result=_tensor(node.meta['val'],node.name)
                dims,expected=conv2d_geometry(specs,attrs)
                dtype=specs[0]['dtype']
                if (result['shape']!=expected or result['dtype']!=dtype
                        or tuple(result['stride'])!=_strides(expected)):
                    raise ValueError('Conv2d output contract differs')
                if dtype=='float32':
                    steps=fp32_patch_steps(dims,operands[0].name,operands[1].name,node.name,
                                           bias=operands[2].name if len(operands)==3 else None)
                    if steps:
                        bindings=dict(zip((operand.name for operand in operands),specs))
                        for step_kind,step_attrs,inputs,name,shape in steps:
                            inputs_specs=[bindings[value] for value in inputs]
                            step_output={'shape':shape,'dtype':dtype,'stride':list(_strides(shape))}
                            signature={'kind':step_kind,'specs':inputs_specs,'attrs':step_attrs}
                            groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                                'kind':step_kind,step_kind:step_attrs,'operands':inputs,
                                'specs':inputs_specs,'output':name,'output_spec':step_output|{'name':name}})
                            bindings[name]=step_output
                            tensors[name]=step_output|{'kind':'intermediate'}
                            names[name]=name
                        continue
                signature={'kind':'conv2d','specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':'conv2d',
                    'conv2d':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if target in ('aten.conv1d.default','aten.convolution.default'):
                from .value_kernels import conv1d_geometry
                if target=='aten.convolution.default':
                    if node.kwargs or len(node.args)!=9 or node.args[6] is not False or any(node.args[7]):raise ValueError('ordinary static Conv1d only')
                    x,w,bias,stride,padding,dilation,_,_,groups_attr=node.args
                else:
                    if not 2<=len(node.args)<=7:raise ValueError('invalid Conv1d signature')
                    x,w=node.args[:2];bias=node.args[2] if len(node.args)>2 else node.kwargs.get('bias')
                    defaults={'stride':[1],'padding':[0],'dilation':[1],'groups':1};pos=dict(zip(defaults,node.args[3:]))
                    if set(node.kwargs)-set(defaults)-{'bias'} or set(pos)&set(node.kwargs):raise ValueError('unqualified Conv1d attributes')
                    options=defaults|pos|{k:v for k,v in node.kwargs.items() if k!='bias'}
                    stride,padding,dilation,groups_attr=(options[k] for k in defaults)
                def scalar(v):
                    if isinstance(v,(list,tuple)) and len(v)==1:v=v[0]
                    if type(v) is not int:raise ValueError('Conv1d attributes must be static integers')
                    return v
                attrs={k:scalar(v) for k,v in zip(('stride','padding','dilation','groups'),(stride,padding,dilation,groups_attr))}
                operands=[x,w]+([bias] if bias is not None else [])
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)];result=_tensor(node.meta['val'],node.name)
                _,expected=conv1d_geometry(specs,attrs)
                if result['shape']!=expected or result['dtype']!='bfloat16':raise ValueError('Conv1d output contract differs')
                signature={'kind':'conv1d','specs':specs,'attrs':attrs};key=sha256(_json(signature).encode()).hexdigest()[:24]
                groups.append({'key':key,'kind':'conv1d','conv1d':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if (target in ('aten.mm.default','aten.bmm.default','aten.matmul.default')
                    and len(node.args)==2 and not node.kwargs
                    and all(isinstance(v,torch.fx.Node) and isinstance(v.meta.get('val'),torch.Tensor)
                            and v.meta['val'].dtype==torch.float32 for v in node.args)):
                from .fp32_contraction import build_fp32_contraction
                operands=list(node.args)
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                rank=len(specs[0]['shape'])
                if target=='aten.mm.default' and rank!=2 or target=='aten.bmm.default' and rank!=3:
                    raise ValueError('mm/bmm rank contract differs')
                program=build_fp32_contraction(specs);result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype:
                    raise ValueError('FP32 contraction output contract differs')
                attrs={'strategy':program.strategy}
                signature={'kind':'fp32_contraction','specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'fp32_contraction','fp32_contraction':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if target=='aten.matmul.default' and len(node.args[0].meta['val'].shape)>3:
                from .batched_matmul import build_batched_matmul
                if node.kwargs or len(node.args)!=2:raise ValueError('batched matmul needs two tensor operands')
                operands=list(node.args);specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                program=build_batched_matmul(specs,{});result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype:raise ValueError('batched matmul output contract differs')
                signature={'kind':'batched_matmul','specs':specs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':'batched_matmul',
                    'batched_matmul':{},'operands':[v.name for v in operands],'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            from .pooling_rules import AVERAGE_TARGETS, average_pool_request, build_average_pool
            if target in AVERAGE_TARGETS:
                operands, attrs = average_pool_request(node)
                specs = [bound_layout_spec(operands[0])]
                program = build_average_pool(specs, attrs)
                result = _tensor(node.meta['val'], node.name)
                if (tuple(result['shape']) != program.shape or result['dtype'] != program.dtype
                        or not all(n == 1 or a == b for n,a,b in
                                   zip(program.shape, result['stride'], _strides(program.shape)))):
                    raise ValueError('average pooling output contract differs')
                result['stride'] = list(_strides(program.shape))
                kind = 'average_pool'
                signature = {'kind': kind, 'specs': specs, 'attrs': attrs}
                groups.append({'key': sha256(_json(signature).encode()).hexdigest()[:24],
                               'kind': kind, kind: attrs, 'operands': [operands[0].name],
                               'specs': specs, 'output': node.name, 'output_spec': result})
                tensors[node.name] = {k: v for k,v in result.items() if k != 'name'} | {'kind': 'intermediate'}
                names[node.name] = node.name
                continue
            if target=='aten.max_pool2d.default':
                from .pooling_rules import max_pool2d_request,validate_max_pool2d
                operands,attrs=max_pool2d_request(node)
                specs=[{k:s[k] for k in ('shape','dtype','stride')}
                       for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                expected=validate_max_pool2d(specs,attrs);result=_tensor(node.meta['val'],node.name)
                if (tuple(result['shape'])!=expected or result['dtype']!='bfloat16'
                        or tuple(result['stride'])!=_strides(expected)):
                    raise ValueError('MaxPool2d output contract differs')
                signature={'kind':'max_pool2d','specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'max_pool2d','max_pool2d':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            from .softmax_rules import TARGETS as SOFTMAX_TARGETS,softmax_request,build_softmax
            if target in SOFTMAX_TARGETS:
                operands,attrs=softmax_request(node)
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                program=build_softmax(specs,attrs);result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype:raise ValueError('softmax output contract differs')
                signature={'kind':'softmax','specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':'softmax',
                    'softmax':attrs,'operands':[v.name for v in operands],'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            from .concat_rules import TARGETS as CONCAT,concat_request,build_concat
            if target in CONCAT:
                from .tcl_layout import _strides
                operands,attrs=concat_request(node)
                specs=[bound_layout_spec(operand) for operand in operands]
                program=build_concat(specs,attrs);result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype:raise ValueError('concat output contract differs')
                result['stride']=list(_strides(program.shape))
                signature={'kind':'concat','specs':specs,'attributes':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':'concat','concat':attrs,
                    'operands':[v.name for v in operands],'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            from .spatial_sampling import TARGETS as SPATIAL, spatial_sampling_request, build_spatial_sampling
            nearest_layout = None
            if target in NEAREST:
                try:
                    nearest_layout = nearest_resize_request(node)
                except ValueError:
                    if target not in SPATIAL:
                        raise
            if target in SPATIAL and nearest_layout is None:
                operands, attrs = spatial_sampling_request(node)
                specs = [{k:s[k] for k in ('shape','dtype','stride')}
                         for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                result = _tensor(node.meta['val'],node.name)
                program = build_spatial_sampling(specs,attrs)
                if (tuple(result['shape']) != program.shape or result['dtype'] != program.dtype
                        or tuple(result['stride']) != _strides(program.shape)):
                    raise ValueError('spatial sampling output contract differs')
                signature = {'kind':'spatial_sampling','specs':specs,'attributes':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                               'kind':'spatial_sampling','spatial_sampling':attrs,
                               'operands':[v.name for v in operands],'specs':specs,
                               'output':node.name,'output_spec':result})
                tensors[node.name] = {k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name] = node.name
                continue
            from .functional_updates import TARGETS as UPDATES,build_functional_update,functional_update_request
            if target in UPDATES:
                operands,attributes=functional_update_request(node)
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                attrs={'operation':UPDATES[target],'attributes':attributes}
                program=build_functional_update(attrs['operation'],specs,attributes);result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype:raise ValueError('functional update output contract differs')
                signature={'kind':'functional_update','specs':specs,'attributes':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':'functional_update','functional_update':attrs,
                    'operands':[v.name for v in operands],'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            from .constant_padding import TARGETS as PADDING,padding_request,build_padding
            if target in PADDING:
                operands,attrs=padding_request(node)
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                program=build_padding(specs,attrs);result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype:raise ValueError('constant padding output contract differs')
                signature={'kind':'constant_padding','specs':specs,'attributes':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'constant_padding','constant_padding':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if nearest_layout is not None:
                source, operations=nearest_layout
                layout={'last':node,'input':source,'operations':operations,'consumed':(node,),
                        'input_spec':_tensor(source.meta['val'],source.name),
                        'output_spec':_tensor(node.meta['val'],node.name)}
            else:
                layout=collect_layout(node)
            if layout is not None:
                last=layout['last'];spec=bound_layout_spec(layout['input'],layout['input_spec']);result=layout['output_spec']
                signature={'kind':'layout','specs':[spec],'operations':layout['operations']}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'layout','operands':[layout['input'].name],'specs':[spec],
                    'output':last.name,'output_spec':result,'layout':{'operations':layout['operations']}})
                consumed.update(layout['consumed']);tensors[last.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[last.name]=last.name
                continue
            if target=='aten.cumsum.default':
                from .prefix_scan import build_int32_prefix_scan
                if (len(node.args)!=2 or set(node.kwargs)-{'dtype'}
                        or node.kwargs.get('dtype') != torch.int32):
                    raise ValueError('only explicit int32 cumsum is qualified for dynamic inputs')
                operand,dim=node.args
                specs=[bound_layout_spec(operand)]
                attrs={'dim':dim}
                program=build_int32_prefix_scan(specs,attrs)
                result=_tensor(node.meta['val'],node.name)
                if (tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype
                        or tuple(result['stride'])!=_strides(program.shape)):
                    raise ValueError('int32 cumsum output contract differs')
                kind='int32_prefix_scan'
                signature={'kind':kind,'specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':kind,kind:attrs,'operands':[operand.name],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name]=node.name
                continue
            from .reduction_rules import TARGETS as REDUCTIONS,attributes as reduction_attributes,build_reduction
            if target in ('aten._pdist_forward.default','aten.col2im.default'):
                if target=='aten.col2im.default':
                    from .fold_rules import build as build_window_reduction, request as fold_request
                    operand,attrs=fold_request(node)
                    kind='column_fold'
                else:
                    from .pairwise_distance import build as build_window_reduction
                    from .proposal_selection import _arguments
                    operand,p=_arguments(node,('self','p'),{'p':2.0})
                    attrs={'p':p};kind='condensed_distance'
                specs=[bound_layout_spec(operand)]
                program=build_window_reduction(specs,attrs)
                result=_tensor(node.meta['val'],node.name)
                if (tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype
                        or tuple(result['stride'])!=_strides(program.shape)):
                    raise ValueError('window reduction output contract differs')
                signature={'kind':kind,'specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':kind,kind:attrs,'operands':[operand.name],'specs':specs,
                    'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                names[node.name]=node.name
                continue
            from .extrema_reduction import (TARGETS as EXTREMA_REDUCTIONS, PAIR_TARGETS,
                                            extrema_attributes, build_extrema)
            from .indexed_pool import TARGETS as INDEX_POOL_TARGETS, request as pool_indices_request, build as build_pool_indices
            if target in EXTREMA_REDUCTIONS or target in INDEX_POOL_TARGETS:
                from operator import getitem
                operand=node.args[0]
                specs=[bound_layout_spec(operand)]
                pool=target in INDEX_POOL_TARGETS
                attrs=pool_indices_request(node) if pool else extrema_attributes(node)
                builder=build_pool_indices if pool else build_extrema
                pair=pool or target in PAIR_TARGETS
                surfaces=[(node,attrs['result'])]
                if pair:
                    if any(user.target is not getitem or len(user.args)!=2 or user.args[0] is not node
                           or type(user.args[1]) is not int or user.args[1] not in (0,1)
                           for user in node.users):
                        raise ValueError('indexed extrema require static result projections')
                    surfaces=[(user,'value' if user.args[1]==0 else 'index')
                              for user in node.users if user.users]
                steps=[]
                for last, mode in surfaces:
                    if mode=='index' and (not output_boundaries or not last.users
                                          or any(user.op!='output' for user in last.users)):
                        raise ValueError('indexed extrema need a compatible CPU return contract')
                    options=attrs | {'result':mode}
                    program=builder(specs,options)
                    result=_tensor(last.meta['val'],last.name)
                    expected_dtype='int64' if mode=='index' else program.dtype
                    if tuple(result['shape'])!=program.shape or result['dtype']!=expected_dtype:
                        raise ValueError('extrema output contract differs')
                    result.update(stride=list(_strides(program.shape)),dtype=program.dtype)
                    kind='indexed_pool' if pool else 'extrema_reduction'
                    signature={'kind':kind,'specs':specs,'attrs':options}
                    steps.append((last,mode,result,{'key':sha256(_json(signature).encode()).hexdigest()[:24],
                         'kind':kind,kind:options,'operands':[operand.name],'specs':specs,
                         'output':last.name,'output_spec':result}))
                for last, mode, result, group in steps:
                    groups.append(group)
                    tensors[last.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'}
                    names[last.name]=last.name
                    if mode=='index':
                        widened_index_returns.add(last.name)
                if pair:
                    consumed.update(node.users)
                continue
            if target in REDUCTIONS:
                from .tcl_layout import _strides
                operand=node.args[0];operands=[operand]
                specs=[bound_layout_spec(operand)]
                attrs={'operation':REDUCTIONS[target],'attributes':reduction_attributes(node)}
                program=build_reduction(attrs['operation'],specs,attrs['attributes']);result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype:raise ValueError('reduction output contract differs')
                result['stride']=list(_strides(program.shape))
                kind='rowwise_sum' if rowwise_geometry(specs,attrs,reduction=True) else 'reduction'
                signature={'kind':kind,'specs':specs,'attributes':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':kind,kind:attrs,
                    'operands':[v.name for v in operands],'specs':specs,'output':node.name,'output_spec':result})
                if kind=='rowwise_sum':groups[-1].update(outputs=[node.name],scope=node.name)
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if target in ('aten.exp.default','aten.softplus.default'):
                from .exp_family import exp_family_request,plan_exp_tiles,validate_exp_family
                operands,attrs=exp_family_request(node)
                specs=[{k:s[k] for k in ('shape','dtype','stride')} for s in (_tensor(v.meta['val'],v.name) for v in operands)]
                result=_tensor(node.meta['val'],node.name)
                try:exp_metadata=validate_exp_family(specs,attrs)
                except ValueError as original:
                    padded = None
                    src = specs[0]
                    from math import prod
                    elements = prod(src['shape'])
                    if (attrs == {'operation': 'exp'} and src['dtype'] == 'float32'
                            and 16 <= elements < 1024 and elements % 16
                            and tuple(src['stride']) == _strides(src['shape'])):
                        width = (elements + 15) // 16 * 16
                        padded = {'shape': [width], 'stride': [1], 'dtype': 'float32'}
                        validate_exp_family([padded], attrs)
                    else:
                        try:axis,tiles=plan_exp_tiles(src,attrs)
                        except ValueError:raise original from None
                    if any(result[k]!=specs[0][k] for k in ('shape','dtype')) or tuple(result['stride'])!=_strides(result['shape']):
                        raise ValueError('tiled exp output contract differs')
                    bindings={operands[0].name:specs[0]};parts=[]
                    def emit(kind,options,inputs,name,output_spec):
                        inputs_specs=[bindings[v] for v in inputs]
                        signature={'kind':kind,'specs':inputs_specs,'attrs':options}
                        groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                            'kind':kind,kind:options,'operands':inputs,'specs':inputs_specs,
                            'output':name,'output_spec':output_spec|{'name':name}})
                        bindings[name]=output_spec
                        tensors[name]=output_spec|{'kind':'intermediate'}
                        names[name]=name
                    if padded is not None:
                        flat = {'shape': [elements], 'stride': [1], 'dtype': 'float32'}
                        flat_name, padded_name, computed = (f'{node.name}:{part}' for part in ('flat', 'pad', 'wide-exp'))
                        emit('layout', {'operations': [{'op': 'reshape', 'shape': [elements]}]},
                             [operands[0].name], flat_name, flat)
                        from .constant_padding import build_padding
                        pad = {'padding': [0, width-elements], 'value': 0.0}
                        build_padding([flat], pad)
                        emit('constant_padding', pad, [flat_name], padded_name, padded)
                        emit('exp_family', attrs, [padded_name], computed, padded)
                        emit('layout', {'operations': [{'op': 'slice', 'dim': 0, 'start': 0, 'end': elements},
                                                        {'op': 'reshape', 'shape': result['shape']}]},
                             [computed], node.name, {k: result[k] for k in ('shape', 'dtype', 'stride')})
                        continue
                    for start,stop,spec in tiles:
                        sliced=f'{node.name}:slice:{start}'
                        emit('layout',{'operations':[{'op':'slice','dim':axis,'start':start,'end':stop}]},
                             [operands[0].name],sliced,spec)
                        part=f'{node.name}:exp:{start}'
                        emit('exp_family',attrs,[sliced],part,spec)
                        parts.append(part)
                    emit('concat',{'dim':axis,'pack_suffix':True},parts,node.name,
                         {k:result[k] for k in ('shape','dtype','stride')})
                    continue
                if tuple(result['shape'])!=exp_metadata['shape'] or result['dtype']!=exp_metadata['dtype']:
                    raise ValueError('qualified exp-family output contract differs')
                signature={'kind':'exp_family','specs':specs,'attrs':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],
                    'kind':'exp_family','exp_family':attrs,'operands':[v.name for v in operands],
                    'specs':specs,'output':node.name,'output_spec':result})
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            from .pointwise_rules import TARGETS,build_pointwise,legacy_pointwise,pointwise_attributes,pointwise_request
            if target in TARGETS and not legacy_pointwise(target,node.args):
                from .tcl_layout import _strides
                operands,attributes=pointwise_request(node)
                if any(not isinstance(v,torch.fx.Node) for v in operands):raise ValueError('pointwise family requires tensor operands; scalar overloads are separate')
                specs=[bound_layout_spec(operand) for operand in operands]
                program=build_pointwise(TARGETS[target],specs,attributes);result=_tensor(node.meta['val'],node.name)
                if tuple(result['shape'])!=program.shape or result['dtype']!=program.dtype:raise ValueError('pointwise PyTorch output contract differs')
                result['stride']=list(_strides(program.shape))
                attrs={'operation':TARGETS[target],'attributes':attributes}
                kind='rowwise_pointwise' if rowwise_geometry(specs,attrs) else 'pointwise'
                signature={'kind':kind,'specs':specs,'attributes':attrs}
                groups.append({'key':sha256(_json(signature).encode()).hexdigest()[:24],'kind':kind,
                    'operands':[v.name for v in operands],'specs':specs,'output':node.name,'output_spec':result,kind:attrs})
                if kind=='rowwise_pointwise':groups[-1].update(outputs=[node.name],scope=node.name)
                tensors[node.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[node.name]=node.name
                continue
            if target in ('aten.linear.default','aten.mm.default','aten.bmm.default','aten.matmul.default'):
                candidate=lower_aten_node(node);kind=candidate.kind
                if kind not in ('linear','mm','batch_linear','bmm'):raise ValueError('unqualified contraction region')
                users=list(node.users)
                if kind in ('linear','batch_linear') and len(users)==1 and str(users[0].target)=='aten.relu.default':last=users[0];consumed.add(last);kind+='_relu'
            elif target in ('aten.add.Tensor','aten.relu.default'):
                if node.kwargs and node.kwargs!={'alpha':1}:raise ValueError('non-default pointwise attributes')
                kind='add' if target=='aten.add.Tensor' else 'relu'
            elif target in ('aten.embedding.default','aten.index_select.default','aten.index.Tensor'):
                if target=='aten.embedding.default':
                    defaults={'padding_idx':-1,'scale_grad_by_freq':False,'sparse':False}
                    keys=list(defaults);positional=dict(zip(keys,node.args[2:]))
                    if len(node.args)>5 or set(node.kwargs)-set(keys) or set(positional)&set(node.kwargs):raise ValueError('unqualified embedding inference attributes')
                    attrs=defaults|positional|dict(node.kwargs);padding=attrs['padding_idx'];vocab=node.args[0].meta['val'].shape[0]
                    if type(padding) is not int or not -vocab<=padding<vocab or any(type(attrs[k]) is not bool for k in keys[1:]):raise ValueError('invalid embedding inference attributes')
                    # Padding/frequency/sparsity change backward only. The frozen
                    # inference contract and external index range remain mandatory.
                elif target=='aten.index.Tensor':
                    if (node.kwargs or len(node.args)!=2 or not isinstance(node.args[1],(tuple,list))
                            or len(node.args[1])!=1 or node.args[1][0] not in prepared):
                        raise ValueError('advanced lookup requires one proved static nonnegative index')
                elif node.kwargs or len(node.args)!=3 or node.args[1]!=0:raise ValueError('lookup requires index_select axis0')
                kind='embedding'
            else:raise ValueError('no public EDF region rule')
            operands=([node.args[0],node.args[2]] if target=='aten.index_select.default' else list(node.args[:2])) if kind=='embedding' else [v for v in node.args if v is not None]
            if node in lookup_indices:
                operands[1] = lookup_indices[node]
            if target=='aten.index.Tensor':operands=[node.args[0],node.args[1][0]]
            if not operands or any(not isinstance(v,torch.fx.Node) for v in operands):raise ValueError('only tensor operands are supported')
            specs=[_tensor(v.meta['val'],v.name) for v in operands];result=_tensor(last.meta['val'],last.name)
            if kind=='embedding':
                index = operands[1]
                index_name = names[index.name]
                if operands[1] in prepared:
                    index_tensor = tensors[index_name]
                    value=prepared[index]['value']
                    if value.numel() and (value.min().item()<0 or value.max().item()>=specs[0]['shape'][0]):raise ValueError('prepared embedding indices outside table range')
                else:
                    index_tensor = checked_index_spec(index, tensors[index_name], {node}, specs[0]['shape'][0],
                                                      supports_int64=checked_int64)
                specs[1]=dict(index_tensor,name=index.name)
                weight,indices=specs
                if (len(weight['shape'])!=2 or weight['dtype'] not in ('bfloat16','float32') or indices['dtype']!='int32'
                        or len(indices['shape']) not in (1,2) or result['dtype']!=weight['dtype']
                        or result['shape']!=indices['shape']+[weight['shape'][1]]):raise ValueError('embedding requires a BF16/FP32 table and 1D/2D int32 indices')
                tensors[index_name] = index_tensor
            elif any(s['dtype']!='bfloat16' for s in [*specs,result]) or len(specs[0]['shape']) not in (2,3) or len(result['shape'])!=len(specs[0]['shape']):
                raise ValueError('qualified region requires BF16 tensors and 2D/3D activations')
            if kind=='add' and (len(specs)!=2 or specs[0]['shape']!=specs[1]['shape']):raise ValueError('broadcast add is not qualified')
            signature={'kind':kind,'specs':[{k:s[k] for k in ('shape','dtype','stride')} for s in specs]}
            key=sha256(_json(signature).encode()).hexdigest()[:24]
            groups.append({'key':key,'kind':kind,'operands':[v.name for v in operands],'specs':signature['specs'],'output':last.name,'output_spec':result})
            tensors[last.name]={k:v for k,v in result.items() if k!='name'}|{'kind':'intermediate'};names[last.name]=last.name
        except (ValueError,KeyError) as e:
            gaps.append({'node':node.name,'op':str(node.target),
                         'reason':'upstream tensor binding unavailable' if isinstance(e,KeyError) else str(e)[:250],
                         'category':'binding_dependency' if isinstance(e,KeyError) else 'rule_or_contract_gap',
                         'detail':str(e)[:250],
                         'module_stack':str(node.meta.get('nn_module_stack',{}))[-500:],
                         'source':str(node.meta.get('stack_trace',''))[-800:]})
    preflight['noncomputational_value_aliases']=value_aliases
    if widened_index_returns:
        if not return_values:
            terminator=next(n for n in ep.graph.nodes if n.op=='output')
            return_values=[{'kind':'tensor','source':value.name} for value in terminator.args[0]]
        def widened(record):
            if record.get('source') not in widened_index_returns:return record
            if record['kind']=='tensor':return record|{'kind':'index64'}
            if record['kind']=='view' and getattr(ExecutionFXB,'supports_index64_views',False):
                return record|{'kind':'index64_view'}
            from .edf_export import EDFExportError
            raise EDFExportError('EXECUTION_RULE_GAP','index widening needs a direct or view return')
        return_values=[widened(record) for record in return_values]
        preflight['return_descriptors']=dict(Counter(record['kind'] for record in return_values))
    if confidence_features:
        preflight['confidence_feature_regions']=sum(g['kind']=='confidence_features' for g in groups)
    if ordered_layer_norm:
        preflight['ordered_layer_norm']={'regions':ordered_regions,
            'unshared_steps':sum(g['steps'] for g in groups if g['kind']=='ordered_norm')}
    # Metadata admission includes consumed subgraph nodes, but never certifies
    # compilation or NPU execution. Preserve dependency failures separately.
    node_gaps={g['node']:g for g in gaps}
    for row in operator_inventory['nodes']:
        gap=node_gaps.get(row['node'])
        row['admission']=gap['category'] if gap else 'metadata_admitted'
        if gap:row['admission_reason']=gap['reason']
    operator_inventory['admission_counts']=dict(Counter(r['admission'] for r in operator_inventory['nodes']))
    (work/'operator-inventory.json').write_text(_json(operator_inventory))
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
        # The LLM summary stays bounded; code can queue every deduplicated cause.
        (work/'failure-groups.json').write_text(_json(list(grouped.values())))
        error=EDFExportError('EXECUTION_RULE_GAP',f"{len(gaps)} unresolved nodes; first={gaps[0]}; details={work/'preflight.json'}")
        from .layer_split import owning_layers
        error.layer_candidates=owning_layers(ep.graph,[g['node'] for g in gaps if g['category']!='binding_dependency'])
        raise error
    admission=preflight|{'status':'admitted_not_compiled','regions':len(groups),
        'unique_kernels':len({g['key'] for g in groups}),'npu_execution':'not_run',
        'compilation':'not_run','output':None,'work':str(work)}
    from .fragmentation_review import review_fragmentation
    admission['fragmentation_review']=review_fragmentation(
        compiler_units=len(groups), unique_edfs=admission['unique_kernels'], runtime_calls=None)
    # Keep this phase receipt on both success and later compiler failure. Tools
    # must not guess a missing file means failed admission or successful execution.
    (work/'preflight.json').write_text(_json(admission))
    # Module scope per produced tensor: fusion selection and multi-NPU stages cut at these boundaries.
    by_name={n.name:n for n in ep.graph.nodes}
    scope_of={n.name:_node_scope(n) for n in ep.graph.nodes if n.op=='call_function'}
    (work/'step-scopes.json').write_text(_json(scope_of))
    # Retain exact recipe requests even when the first compiler job fails.
    from .io import write_json
    unique_groups = {group['key']: group for group in groups}
    requests = {key: {'kind': group['kind'], 'specs': group['specs'],
                     'attrs': group.get(group['kind']), 'artifact_root': str(artifact_root.absolute())}
                for key, group in unique_groups.items()}
    write_json(work/'compile-requests.json', requests)
    output_node=next(n for n in ep.graph.nodes if n.op=='output')
    raw_outputs=[n.name for n in output_node.args[0]]
    partial=[];partial_report=None
    if region_fusion in ('partial','pointwise'):
        from .aten_region_selection import select_regions
        from .tcl_region import eligible_group
        if state_inputs or state_updates:
            partial_report={'status':'stateful_entry_skipped'}
        else:
            oversized_regions=0
            def build_partial(candidate, outputs):
                nonlocal oversized_regions
                for group in candidate:
                    for name,spec in zip(group['operands'],group['specs']):
                        if name not in tensors or any(spec[k]!=tensors[name][k] for k in ('shape','dtype','stride')):
                            return None
                region=_closed_region(candidate,outputs,extended=True)
                if (region is not None and _split_large_layers
                        and region_contraction_products(region['region']) > BF16_COMPILE_PRODUCTS):
                    oversized_regions+=1
                    return None  # Smaller regions can still be considered.
                return region
            def allowed(group):
                return eligible_group(group) and (
                    region_fusion=='partial' or group['kind'] in ('pointwise','add','relu'))
            partial,partial_report=select_regions(
                groups,[names[n] for n in raw_outputs],names.__getitem__,build_partial,
                allowed_kinds=allowed,
                scope_of={g['output']:scope_of.get(g['output'].split(':')[0], '') for g in groups},
                keep_alternatives=True)
            if oversized_regions:
                partial_report['oversized_regions_split']=oversized_regions
        admission['partial_fusion']=partial_report
        write_json(work/'aten-fusion.json',partial_report)
        write_json(work/'preflight.json',admission)
    if preflight_only:return admission
    if prepared_validator is not None:
        before = str(ep.graph) + str(ep.graph_signature)
        admission['prepared_validation'] = prepared_validator(ep)
        if before != str(ep.graph) + str(ep.graph_signature):
            raise ValueError('Prepared validator mutated the planned graph')
        admission['prepared_graph_sha256'] = sha256(before.encode()).hexdigest()
        write_json(work/'preflight.json', admission)
    old_groups=groups
    fused=_closed_region(
        [g|{'operands':[names[name] for name in g['operands']]} for g in groups],
        [names[name] for name in raw_outputs],
    ) if region_fusion=='whole' else None
    fusion_rejection=None
    if fused is not None and _split_large_layers:
        products=region_contraction_products(fused['region'])
        if products > BF16_COMPILE_PRODUCTS:
            fusion_rejection={'code':'COMPILE_SIZE_SPLIT','contraction_products':products}
            fused=None
    if fused is not None:
        groups=[fused]
        write_json(work/'fusion-compile-requests.json', {
            fused['key']:{'kind':'region','specs':fused['specs'],'attrs':fused['region'],
                          'artifact_root':str(artifact_root.absolute())}})
    preflight_s=time.perf_counter()-started-capture_s;compile_started=time.perf_counter()
    compiled_regions={}
    merged_groups=[]
    if partial:
        candidates={}
        occurrences={}
        for indices,candidate in partial:
            key=candidate['key']
            candidates[key]=candidate
            occurrences.setdefault(key,[]).append((indices,candidate))
        results={}
        rejected_codes={'TCL_COMPILE_FAILED','TCL_COMPILE_TIMEOUT','ABI_ARITY_MISMATCH',
                        'ABI_METADATA_MISMATCH','REGION_COMPILE_REJECTED'}
        occupied=set();removed=set();replacements={};attempted={}
        budget_skipped=0
        from importlib.util import find_spec
        can_merge=find_spec('fxbex.merged') is not None
        for _ in range(region_compile_limit + 1):
            available={key:[use for use in uses if occupied.isdisjoint(use[0])]
                       for key,uses in occurrences.items() if key not in results}
            available={key:uses for key,uses in available.items() if uses}
            if not available:break
            if len(results)==region_compile_limit:
                budget_skipped=len(available)
                break
            key=min(available,key=lambda key:(candidates[key]['region_schedule']!='gated_linear',
                                             -sum(len(ids)-1 for ids,_ in available[key]),key))
            g=candidates[key]
            attempted[key]={'kind':'region','specs':g['specs'],'attrs':g['region'],
                            'artifact_root':str(artifact_root.absolute())}
            write_json(work/'fusion-compile-requests.json',attempted)
            started_region=time.perf_counter()
            try:
                uses=available[key]
                sdk_runnable=None
                if can_merge and g['region_schedule']=='gated_linear':
                    contiguous=[(ids,c) for ids,c in uses if ids==tuple(range(ids[0],ids[-1]+1))]
                    if contiguous:
                        from .fxb_export.merged_regions import compile_runnable
                        sdk_runnable=compile_runnable(g['region'])
                        uses=contiguous
                if sdk_runnable is None:
                    compiled_regions[key]=_compile_group(('region',g['specs'],str(artifact_root),g['region']))
            except EDFExportError as error:
                if error.code not in rejected_codes:raise
                results[key]={'status':'rejected','code':error.code,'reason':str(error)[-1000:]}
            else:
                results[key]={'status':'compiled_not_runtime_validated',
                              'format':'sdk_runnable' if sdk_runnable is not None else 'edf'}
                if sdk_runnable is None:
                    results[key]['reused']=bool(compiled_regions[key]['compile_reused'])
                for indices,replacement in uses:
                    if not occupied.isdisjoint(indices):continue
                    occupied.update(indices)
                    if sdk_runnable is not None:
                        merged_groups.append(([old_groups[i]['output'] for i in indices],
                                              replacement['operands'],key,sdk_runnable))
                        continue
                    removed.update(indices[:-1])
                    replacements[indices[-1]]=replacement
            results[key]['compile_s']=time.perf_counter()-started_region
            results[key]['ops']=[node['op'] for node in g['region']['nodes']]
            results[key]['schedule']=g['region_schedule']
            partial_report['compilation']=results
            write_json(work/'aten-fusion.json',partial_report)
        groups=[replacements.get(i,g) for i,g in enumerate(groups) if i not in removed]
        deleted={old_groups[i]['output'] for i in removed}
        tensors={k:v for k,v in tensors.items() if k not in deleted}
        partial_report.update(applied_regions=len(replacements),removed_steps=len(removed),
                              applied_region_sizes=dict(Counter(len(g['region']['nodes'])
                                                                for g in replacements.values())),
                              compile_budget_skipped=budget_skipped)
        write_json(work/'aten-fusion.json',partial_report)
    def failed_nodes(error):
        from .split_retry import origin
        from .layer_split import owning_layers
        keys=set(getattr(error,'failed_keys',()))
        outputs=[g['output'] for g in groups if g['key'] in keys and g['output'] in by_name]
        error.failed_nodes=sorted({origin(by_name[name]) for name in outputs})
        from .split_retry import has_split_rule
        budget=set(getattr(error,'budget_keys',()))
        error.whole_nodes=sorted({origin(by_name[g['output']]) for g in groups if g['key'] in budget
                                  and g['output'] in by_name and not has_split_rule(by_name[g['output']])})
        # A rejected kernel inside a splittable layer (fused projection, attention) splits that layer first.
        error.layer_candidates=owning_layers(ep.graph,outputs)
        return error
    try:
        regular=[g for g in groups if g['key'] not in compiled_regions]
        unique,records=_compile_groups(regular,artifact_root,compile_workers,
            progress_path=work/('fusion-compile-status.json' if fused else 'compile-status.json'))
        for key, record in compiled_regions.items():
            unique[key]=candidates[key]
            records.append(record)
    except EDFExportError as error:
        if fused is None or error.code not in ('TCL_COMPILE_FAILED','TCL_COMPILE_TIMEOUT','ABI_ARITY_MISMATCH','ABI_METADATA_MISMATCH','REGION_COMPILE_REJECTED'):raise failed_nodes(error)
        fusion_rejection={'code':error.code,'error':str(error)[:1500]};groups=old_groups
        try:unique,records=_compile_groups(groups,artifact_root,compile_workers,progress_path=work/'compile-status.json')
        except EDFExportError as error:raise failed_nodes(error)
    compile_s=time.perf_counter()-compile_started;kernels={};by_key=dict(zip(unique,records))
    for key,record in by_key.items():
        if 'fragment' in record:continue
        kernels[key]={k:record[k] for k in ('edf_path','edf_sha256','abi','expected_num_fusion')}
        kernels[key]['execution_kind']='static_value_preparation' if record.get('source_identity',{}).get('operation') in ('iota','prepared_constant') else 'npu_compute'
    if not records and not return_values:raise ValueError('graph has no executable regions')
    if not records and any(spec['kind']!='user_input' for spec in tensors.values()):
        raise ValueError('Metadata-only graphs may reference request inputs only')
    first=records[0] if records else {
        'compatibility': {},'compiler_identity': {'version':'not_applicable','revision':'metadata_only'}}
    if any(r['compatibility']!=first['compatibility'] or r['compiler_identity']!=first['compiler_identity'] for r in records):raise ValueError('mixed SDK/compiler outputs')
    steps=[]
    for g in groups:
        record=by_key[g['key']]
        if 'fragment' in record:
            from .ordered_norm_binding import append_resident_fragment
            inspection_start=len(steps)
            append_resident_fragment(record['fragment'],[names[n] for n in g['operands']],g['outputs'],
                                     tensors,steps,kernels,g['scope'])
            g['inspection_steps']=steps[inspection_start:]
            continue
        arguments=[(n if g['kind']=='region' else names[n])
                   for n in (g['operands'][s['user_index']] for s in record['inputs'])]
        steps.append({'kernel':g['key'],'inputs':arguments,'outputs':[g['output']]})
        source=g['output'].split(':')[0]  # region rules name their pieces '<node>:<part>'
        if source in scope_of:steps[-1]['scope']=scope_of[source]
    outputs=[names[n] for n in raw_outputs]
    if fused is not None and fusion_rejection is None:
        live={g['output'] for g in groups}
        tensors={k:v for k,v in tensors.items() if v['kind']!='intermediate' or k in live}
    updates={state:outputs[i] for state,i in state_updates.items()}
    for state,target in updates.items():
        if any(states[state][k]!=tensors[target][k] for k in ('shape','dtype','stride')):raise ValueError('state update metadata differs')
    schema = 4 if return_values else 3 if any('index_input_dtype' in spec for spec in tensors.values()) else 2 if buffer_guards else 1
    # wire id: the external fxbex validator matches this legacy prefix, so it is not renamed
    plan={'schema':f'tclmachine.execution-plan.v{schema}','source_metadata':metadata,
          'source_identity':binding.contract['source_identity'],'compatibility':first['compatibility'],
          'compiler_identity':first['compiler_identity'],'device_config':{'fusion':8,'mesh':'single'},
          'tensors':tensors,'kernels':kernels,'entries':{'forward':{'inputs':[s['name'] for i,s in enumerate(user) if i not in state_inputs],
              'steps':steps,'outputs':[outputs[i] for i in visible],'state_updates':updates}}}
    if return_values:
        actual=[]
        for record in return_values:
            record=record | {key:names[record[key]] for key in ('source','count','target') if key in record}
            actual.append(record)
        # Two logical returns may share the same dense physical base.
        entry=plan['entries']['forward']
        entry['outputs']=list(dict.fromkeys(entry['outputs']))
        entry['return_values']=actual
    if ordered_regions:
        plan['source_identity']=dict(plan['source_identity'],ordered_layer_norm='finite_fp32_opt_in')
    if confidence_records:
        plan['source_identity']=dict(plan['source_identity'],confidence_features='finite_fp32_opt_in')
    if group_norms:
        plan['source_identity']=dict(plan['source_identity'],group_norm='fp32_two_pass_opt_in')
    if fp32_tile_mib!=128:
        plan['source_identity']=dict(plan['source_identity'],fp32_tile_mib=fp32_tile_mib)
    if preflight['materialized_fp32_contractions']:
        plan['source_identity']=dict(plan['source_identity'],
            compile_safety={'policy':'bounded_fp32_output_tiles_v1',
                            'rewritten_contractions':len(preflight['materialized_fp32_contractions'])})
    if bf16_linear_tiles:
        plan['source_identity']=dict(plan['source_identity'],
            bf16_compile_safety={'policy':'independent_output_tiles_v1','layers':len(bf16_linear_tiles)})
    if proposal_indices:
        plan['source_identity']=dict(plan['source_identity'],topk_ties='smaller_row_index_first')
    if buffer_guards:
        plan['frozen_buffer_guards']=[buffer_guards[k] for k in sorted(buffer_guards)]
        plan['source_identity']=dict(plan['source_identity'],compile_time_buffer_specialization=True)
    extra_members=None
    if original_checkpoint is not None:
        from .checkpoint_binding import bind_original_checkpoint,model_values
        # Split retry may lift weight row blocks into new parameters of the exported program.
        plan,extra_members=bind_original_checkpoint(plan,model_values(model)|model_values(ep),original_checkpoint)
    (work/'execution-plan.json').write_text(_json(plan))
    from .io import write_json
    recipes = {
        key: {'kind': group['kind'], 'specs': group['specs'], 'attrs': group[group['kind']],
              'edf_sha256': kernels[key]['edf_sha256']}
        for key, group in unique.items()
        if group['kind'] in ('layout', 'pointwise', 'fp32_contraction')
    }
    write_json(work/'kernel-recipes.json', recipes)
    package_started=time.perf_counter()
    package_options={'merged_groups':merged_groups} if merged_groups else {}
    result=export_execution_plan(plan,output,extra_members=extra_members or None,**package_options)
    if kernels:
        from .inspector.mapping import retain_mapping
        retain_mapping(output,plan,ep,groups,names,by_key)
    if merged_groups:
        merged_count=result.get('merged_regions',0)
        partial_report['sdk_merged_regions']=merged_count
        if merged_count:
            partial_report['applied_regions']+=merged_count
            sizes=partial_report['applied_region_sizes']
            sizes[3]=sizes.get(3,0)+merged_count
        write_json(work/'aten-fusion.json',partial_report)
    report={'status':'built_not_runtime_validated','contract_owner':'FuryNo5','output':str(output),
            'plan':str(work/'execution-plan.json'),'preflight':str(work/'preflight.json'),
            'regions':len(groups),'unique_kernels':len(kernels),'execution_steps':len(steps),
            'reused_kernels':sum(r['compile_reused'] for r in records),'package':result,
            'fusion':{'applied':bool(compiled_regions) or bool(result.get('merged_regions')) or (fused is not None and fusion_rejection is None),
                      'original_regions':len(old_groups),'rejection':fusion_rejection,
                      'policy':region_fusion,'partial':partial_report},
            'timings_s':{'capture':capture_s,'binding_and_preflight':preflight_s,'parallel_compile':compile_s,
                         'package':time.perf_counter()-package_started,'total':time.perf_counter()-started}}
    report['fragmentation_review']=review_fragmentation(
        compiler_units=len(groups), execution_plan_steps=len(steps), unique_edfs=len(kernels),
        merged_groups=result.get('merged_regions',0), runtime_calls=None)
    (work/'result.json').write_text(_json(report));return report
