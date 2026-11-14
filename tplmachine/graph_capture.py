"""Inference capture and narrowly scoped public normalization of grad-mode graphs."""

from copy import deepcopy


def _with_graph(exported, graph, signature, *, constants=None):
    import torch

    graph.lint()
    return torch.export.ExportedProgram(
        root=exported.graph_module, graph=graph, graph_signature=signature,
        state_dict=exported.state_dict, range_constraints=deepcopy(exported.range_constraints),
        module_call_graph=deepcopy(exported.module_call_graph), example_inputs=exported.example_inputs,
        constants=exported.constants if constants is None else constants, verifiers=exported.verifiers,
    )


def prune_unused_lifted_constants(exported):
    """Remove unused constant placeholders while preserving the public input ABI."""
    import operator
    import torch
    from torch.export.graph_signature import InputKind, TensorArgument

    specs = exported.graph_signature.input_specs
    candidates = {spec.arg.name for spec in specs if spec.kind == InputKind.CONSTANT_TENSOR
                  and isinstance(spec.arg, TensorArgument)}
    if not candidates:
        return exported
    preserved = {
        argument.name for entry in exported.module_call_graph if entry.signature is not None
        for argument in (*entry.signature.inputs, *entry.signature.outputs)
        if isinstance(argument, TensorArgument)
    }
    graph = deepcopy(exported.graph)

    def keep(node):
        if node.name in preserved or node.is_impure():
            return True
        if node.op == 'call_function' and node.target is not operator.getitem:
            return not isinstance(node.target, torch._ops.OpOverload) or node.target.namespace != 'aten'
        return node.op in ('call_module', 'call_method')

    # Export can retain a dead pure branch between the constant and the output.
    graph.eliminate_dead_code(is_impure_node=keep)
    dead = {
        node.name for node in graph.nodes if node.op == 'placeholder'
        and node.name in candidates and node.name not in preserved and not node.users
    }
    if not dead:
        return exported
    for node in list(graph.nodes):
        if node.name in dead:
            graph.erase_node(node)
    signature = deepcopy(exported.graph_signature)
    signature.input_specs[:] = [spec for spec in signature.input_specs
                                if not isinstance(spec.arg, TensorArgument) or spec.arg.name not in dead]
    live_targets = {spec.target for spec in signature.input_specs}
    dropped_targets = {spec.target for spec in specs if isinstance(spec.arg, TensorArgument)
                       and spec.arg.name in dead} - live_targets
    constants = {target: value for target, value in exported.constants.items() if target not in dropped_targets}
    return _with_graph(exported, graph, signature, constants=constants)


def _eval_dropout(exported):
    """Eliminate only statically proven eval dropout through the public exporter."""
    import torch
    nodes=[n for n in exported.graph.nodes if n.op=='call_function' and n.target==torch.ops.aten.dropout.default]
    if not nodes:return exported
    for n in nodes:
        if n.kwargs or len(n.args)!=3 or n.args[2] is not False or type(n.args[1]) not in (int,float) or not 0<=n.args[1]<=1:
            return exported
    def identity(input,p,train):
        if train is not False:raise ValueError('eval dropout requires static train=False')
        return input
    # ExportedProgram updates both graph and output signatures, including aliases.
    normalized=exported.run_decompositions({torch.ops.aten.dropout.default:identity})
    from .export import normalize_metadata_assertions
    normalize_metadata_assertions(normalized)
    normalize_integer_identities(normalized)
    return normalized


def normalize_exported(exported, *, preserve_layer_norm=False):
    """Inline grad-mode graphs and functionalize mutations; retain state semantics.

    An empty decomposition table functionalizes/inlines these wrappers without
    opting into the default decomposition set. Qualified layer norm uses its
    explicit public decomposition; contractions remain intact.
    Remaining attributes are deliberately retained for the binding owner's guard.
    """
    import torch
    if not isinstance(exported,torch.export.ExportedProgram):
        raise TypeError('normalize_exported requires a torch.export.ExportedProgram')
    if type(preserve_layer_norm) is not bool:
        raise ValueError('preserve_layer_norm must be bool')
    from .export import normalize_metadata_assertions
    normalize_metadata_assertions(exported)
    exported=prune_unused_lifted_constants(exported)
    normalize_integer_identities(exported)
    normalize_static_splits(exported)
    if not preserve_layer_norm:exported=normalize_layer_norm(exported)
    attrs=[n for n in exported.graph.nodes if n.op=='get_attr']
    mutable=any(n.op=='call_function' and getattr(getattr(n.target,'_schema',None),'is_mutable',False)
                for n in exported.graph.nodes)
    if not attrs and not mutable:return materialize_value_inputs(_eval_dropout(exported))
    if attrs:
        grad_wrapper=getattr(torch.ops.higher_order,'wrap_with_set_grad_enabled',None)
        if grad_wrapper is None:return exported
        for node in attrs:
            try:value=exported.graph_module.get_submodule(str(node.target))
            except AttributeError:return exported
            if not isinstance(value,torch.fx.GraphModule) or not node.users:return exported
            if not all(user.op=='call_function' and user.target is grad_wrapper
                       and len(user.args)>=2 and type(user.args[0]) is bool
                       and user.args[1] is node for user in node.users):
                return exported
    # Real input/buffer mutations become explicit signature outputs. The binder
    # still rejects those unless an owner implements the corresponding state ABI.
    normalized=exported.run_decompositions({})
    from .export import normalize_metadata_assertions
    normalize_metadata_assertions(normalized)
    normalize_integer_identities(normalized)
    normalize_static_splits(normalized)
    if not preserve_layer_norm:normalized=normalize_layer_norm(normalized)
    return materialize_value_inputs(_eval_dropout(normalized))


def capture_for_export(model,inputs,*,preserve_layer_norm=False):
    """Capture inference only; do not mutate training flags, weights or source config."""
    import torch
    if isinstance(model,torch.export.ExportedProgram):
        return normalize_exported(model,preserve_layer_norm=preserve_layer_norm)
    with torch.no_grad():
        exported=torch.export.export(model,tuple(inputs),strict=False)
    return normalize_exported(exported,preserve_layer_norm=preserve_layer_norm)


def canonicalize_channels_last_outputs(exported):
    """Return a graph with explicit contiguous copies of channels-last outputs."""
    from dataclasses import replace

    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.export.graph_signature import OutputKind, TensorArgument

    output = next(node for node in exported.graph.nodes if node.op == 'output')
    specs = exported.graph_signature.output_specs
    if any(spec.kind != OutputKind.USER_OUTPUT or not isinstance(spec.arg, TensorArgument)
           for spec in specs):
        return exported, []  # The binder owns mutations and unsupported output types.
    if len(output.args) != 1 or not isinstance(output.args[0], (tuple, list)):
        return exported, []
    values = output.args[0]
    if len(values) != len(specs) or any(not isinstance(node, torch.fx.Node) or node.name != spec.arg.name
                                      for node, spec in zip(values, specs)):
        return exported, []

    def needs_copy(node):
        value = node.meta.get('val')
        return (isinstance(value, FakeTensor) and value.layout == torch.strided
                and value.device.type == 'cpu' and not value.requires_grad and value.ndim == 4
                and value.dtype in (torch.bfloat16, torch.float32)
                and all(type(size) is int and size > 0 for size in value.shape)
                and not value.is_contiguous() and value.is_contiguous(memory_format=torch.channels_last))

    indices = [index for index, node in enumerate(values) if needs_copy(node)]
    if not indices:
        return exported, []
    # Share lifted weights and copy the graph/signature before changing the caller's output ABI.
    graph = deepcopy(exported.graph)
    signature = deepcopy(exported.graph_signature)
    output = next(node for node in graph.nodes if node.op == 'output')
    values = list(output.args[0])
    copies = {}
    changes = []
    for index in indices:
        node = values[index]
        value = node.meta['val']
        packed = copies.get(node)
        if packed is None:
            with graph.inserting_before(output):
                packed = graph.call_function(torch.ops.aten.clone.default, (node,),
                                             {'memory_format': torch.contiguous_format})
            packed.meta.update(node.meta)
            packed.meta.pop('tensor_meta', None)
            packed.meta['val'] = value.contiguous()
            copies[node] = packed
        values[index] = packed
        spec = signature.output_specs[index]
        signature.output_specs[index] = replace(spec, arg=TensorArgument(packed.name))
        changes.append({'index': index, 'source': node.name, 'output': packed.name,
                        'source_stride': list(value.stride()), 'output_stride': list(packed.meta['val'].stride())})
    output.args = (tuple(values),)
    canonical = _with_graph(exported, graph, signature)
    return materialize_value_inputs(canonical), changes


def normalize_integer_identities(exported):
    """Remove internal exact integer identities; floating signed-zero rules differ.

    Keep output nodes unchanged because ExportedProgram output names are an ABI.
    This is metadata-driven graph normalization, not CPU tensor evaluation.
    """
    import torch
    removed=[]
    allowed={'aten.add.Tensor':0,'aten.add.Scalar':0,'aten.sub.Tensor':0,
             'aten.sub.Scalar':0,'aten.mul.Tensor':1,'aten.mul.Scalar':1}
    for node in list(exported.graph.nodes):
        if node.op!='call_function' or str(node.target) not in allowed or len(node.args)!=2:
            continue
        x,scalar=node.args
        if (not isinstance(x,torch.fx.Node) or type(scalar) is not int or scalar!=allowed[str(node.target)]
                or node.kwargs not in ({},{'alpha':1}) or any(n.op=='output' for n in node.users)):
            continue
        value=x.meta.get('val');result=node.meta.get('val')
        if (not isinstance(value,torch.Tensor) or value.dtype not in (torch.int32,torch.int64)
                or not isinstance(result,torch.Tensor) or result.dtype!=value.dtype
                or any(type(n) is not int for n in (*value.shape,*result.shape)) or result.shape!=value.shape):
            continue
        node.replace_all_uses_with(x);exported.graph.erase_node(node);removed.append(node.name)
    exported.graph.lint();exported.graph_module.recompile()
    return removed


def normalize_layer_norm(exported):
    """One public PyTorch decomposition reuses sum/mean and pointwise families."""
    import torch
    target=torch.ops.aten.layer_norm.default
    if not any(n.op=='call_function' and n.target==target for n in exported.graph.nodes):return exported
    from .public_decompositions import inference_layer_norm
    def layer_norm(input,normalized_shape,weight=None,bias=None,eps=1e-5,cudnn_enable=True):
        return inference_layer_norm(input.contiguous(),normalized_shape,weight,bias,eps)[0].contiguous()
    result=exported.run_decompositions({target:layer_norm})
    from .export import normalize_metadata_assertions
    normalize_metadata_assertions(result)
    return result


def _value_consumer_reason(node, value_ops):
    """Pure eligibility check; do not cross observable layout or mutation uses."""
    import torch
    if node.op == 'output':return 'escaping_output'
    if node.op != 'call_function':return 'unknown_consumer'
    if getattr(getattr(node.target,'_schema',None),'is_mutable',True):return 'mutable_or_unknown_consumer'
    target = str(node.target)
    if target in ('aten.clone.default', 'aten.contiguous.default'):
        source = getattr(node.args[0], 'meta', {}).get('val') if len(node.args) == 1 else None
        result = node.meta.get('val')
        memory_format = node.kwargs.get('memory_format', torch.contiguous_format if 'contiguous' in target else None)
        if (set(node.kwargs) <= {'memory_format'} and memory_format is torch.contiguous_format
                and isinstance(source, torch.Tensor) and isinstance(result, torch.Tensor)
                and not source.is_contiguous() and result.is_contiguous()):
            return None
    if target not in value_ops:return 'stride_sensitive_or_unknown_consumer'
    if target=='aten.native_layer_norm.default':
        output=node.meta.get('val')
        if (isinstance(output,tuple) and len(output)==3
                and all(isinstance(item,torch.Tensor) and item.is_contiguous() for item in output)):
            return None
    result=node.meta.get('val')
    if not isinstance(result,torch.Tensor):return 'non_tensor_consumer'
    if target == 'aten.upsample_bilinear2d.vec':
        # Prove the value boundary independently of whether resize has an EDF rule.
        args = node.args
        if (node.kwargs or len(args) not in (3, 4) or args[2] is not False
                or (len(args) == 4 and args[3] is not None)):
            return 'unqualified_bilinear_layout'
        size = args[1]
        source = getattr(args[0], 'meta', {}).get('val')
        if (not isinstance(source, torch.Tensor) or source.layout != torch.strided or source.ndim != 4
                or source.dtype not in (torch.bfloat16, torch.float32) or source.dtype != result.dtype
                or any(type(n) is not int or n <= 0 for n in source.shape)
                or not source.is_contiguous(memory_format=torch.channels_last)
                or not isinstance(size, (tuple, list)) or len(size) != 2
                or any(type(n) is not int or n <= 0 for n in size)
                or tuple(result.shape) != (*source.shape[:2], *size)):
            return 'unqualified_bilinear_layout'
    # Identity casts can retain view aliases, including type_as whose ATen
    # schema does not annotate that alias. A changed dtype proves a copy.
    if target in ('aten.to.dtype','aten.type_as.default'):
        source=getattr(node.args[0],'meta',{}).get('val') if node.args else None
        if not isinstance(source,torch.Tensor) or source.dtype==result.dtype:return 'aliasing_consumer'
    elif any(result.alias_info is not None for result in node.target._schema.returns):
        return 'aliasing_consumer'
    return None


def materialize_value_inputs(exported):
    """Explicit NPU layout boundaries, only before value-oriented dense consumers.

    Reuse the existing closed layout TCL path. Never change escaping views,
    unknown/stride-sensitive consumers, external ABI strides or mutation rules.
    This is a metadata graph rewrite, not a host tensor copy.
    """
    # Later public decompositions can expose split/getitem after the first pass.
    normalize_static_splits(exported)
    import torch
    from .pointwise_rules import TARGETS
    from .reduction_rules import TARGETS as REDUCTIONS
    from .aten import RULES
    from .functional_updates import TARGETS as UPDATES
    from .concat_rules import TARGETS as CONCAT
    from .softmax_rules import TARGETS as SOFTMAX
    from .nearest_resize import TARGETS as NEAREST
    from .bounded_trig import TARGETS as TRIG
    from .graph_layout import _operation,layout_frontier_reason,collect_layout
    changed=False
    # Full slices created by indexing syntax frequently sit between a
    # predicate and the consumer that can lower it.
    from .static_slices import normalize_slice
    for node in list(exported.graph.nodes):
        if (node.op != 'call_function' or node.target != torch.ops.aten.slice.Tensor or not node.args
                or not isinstance(node.args[0], torch.fx.Node)
                or any(user.op == 'output' for user in node.users)):
            continue
        source = node.args[0]
        before, after = source.meta.get('val'), node.meta.get('val')
        if (not isinstance(before, torch.Tensor) or not isinstance(after, torch.Tensor)
                or before.layout != torch.strided or after.layout != torch.strided
                or before.dtype != after.dtype or before.device != after.device
                or any(type(n) is not int for n in (*before.shape, *after.shape, *before.stride(), *after.stride(),
                                                  before.storage_offset(), after.storage_offset()))
                or before.shape != after.shape or before.stride() != after.stride()
                or before.storage_offset() != after.storage_offset()):
            continue
        try:
            operation = _operation(node, torch)
            axis = operation['dim']
            if not -before.ndim <= axis < before.ndim:
                continue
            length = before.shape[axis]
            geometry = normalize_slice(length, operation['start'], operation['end'], operation['step'])
        except (ValueError, TypeError, KeyError):
            continue
        if geometry.start == 0 and geometry.step == 1 and geometry.count == length:
            node.replace_all_uses_with(source)
            exported.graph.erase_node(node)
            changed=True
    # A default same-dtype conversion is the original tensor, including strides.
    for node in list(exported.graph.nodes):
        if (node.op != 'call_function' or node.target not in (torch.ops.aten.to.dtype, torch.ops.aten.type_as.default)
                or len(node.args) != 2 or node.kwargs or not isinstance(node.args[0], torch.fx.Node)
                or any(user.op == 'output' for user in node.users)):
            continue
        source, dtype = node.args
        before, after = source.meta.get('val'), node.meta.get('val')
        if node.target is torch.ops.aten.type_as.default:
            other = dtype.meta.get('val') if isinstance(dtype, torch.fx.Node) else None
            if not isinstance(other, torch.Tensor) or not isinstance(before, torch.Tensor) or other.device != before.device:
                continue
            dtype = other.dtype
        if (isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor)
                and before.dtype == after.dtype == dtype and before.device == after.device
                and before.layout == after.layout == torch.strided
                and all(type(n) is int for n in (*before.shape, *after.shape, *before.stride(), *after.stride(),
                                                  before.storage_offset(), after.storage_offset()))
                and before.shape == after.shape and before.stride() == after.stride()
                and before.storage_offset() == after.storage_offset()):
            node.replace_all_uses_with(source)
            exported.graph.erase_node(node)
            changed = True
    value_ops=set(TARGETS)|set(REDUCTIONS)|set(RULES)|set(UPDATES)|set(CONCAT)|set(SOFTMAX)|set(NEAREST)|set(TRIG)|{
        'aten.conv1d.default','aten.conv2d.default','aten.convolution.default','aten.pad.default','aten.constant_pad_nd.default',
        'aten.exp.default','aten.softplus.default','aten.upsample_bilinear2d.vec','aten.max_pool2d.default',
        'aten.scaled_dot_product_attention.default','aten.conv_transpose2d.input','aten.repeat_interleave.self_int',
        'aten.layer_norm.default','aten.native_layer_norm.default','aten.baddbmm.default','aten.einsum.default'}
    propagator=None
    order={n:i for i,n in enumerate(exported.graph.nodes)}
    def metadata(value):
        if isinstance(value,torch.Tensor):
            return (value.dtype,value.device,value.layout,tuple(value.shape),tuple(value.stride()),value.storage_offset(),value.requires_grad)
        if isinstance(value,(tuple,list)):return (type(value),tuple(metadata(x) for x in value))
        return (type(value),str(value))
    def refresh(packed,source,mode):
        nonlocal propagator
        import heapq
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp
        if propagator is None:
            propagator=FakeTensorProp(exported.graph_module,mode=mode)
            propagator.env={n:n.meta.get('val') for n in exported.graph.nodes}
        order.setdefault(packed,order[source]+.5)
        propagator.env[packed]=packed.meta['val']
        from itertools import count
        sequence=count()
        queue=[];pending=set();previous={}
        def enqueue(node):
            if node not in pending:
                heapq.heappush(queue,(order[node],next(sequence),node));pending.add(node)
        for user in packed.users:enqueue(user)
        with mode:
            while queue:
                _,_,node=heapq.heappop(queue);pending.remove(node)
                previous[node]=(dict(node.meta),propagator.env[node],node.target)
                before=metadata(node.meta.get('val'))
                try:
                    propagator.env[node]=propagator.run_node(node)
                except (RuntimeError, ValueError):
                    # Capture already proved this view legal on the original layout.
                    # A view returned to the caller must retain its alias contract.
                    if (node.target != torch.ops.aten.view.default
                            or any(user.op == 'output' for user in node.users)
                            or not isinstance(previous[node][1], torch.Tensor)
                            or not previous[node][1].is_contiguous()):
                        return previous, 'layout_propagation_failed'
                    node.target = torch.ops.aten.reshape.default
                    try:
                        propagator.env[node] = propagator.run_node(node)
                    except (RuntimeError, ValueError):
                        return previous, 'layout_propagation_failed'
                if metadata(node.meta.get('val'))!=before:
                    for user in node.users:enqueue(user)
        return previous,None
    escaping_layouts={}
    for node in exported.graph.nodes:
        value=node.meta.get('val')
        # Value operators can also propagate their input memory format to an output.
        if (isinstance(value,torch.Tensor) and value.layout==torch.strided
                and any(user.op=='output' for user in node.users)):
            escaping_layouts[node]=metadata(value)
    def pack(node,users):
        value=node.meta['val']
        first_user=min(users,key=order.__getitem__)
        packed=(first_user if first_user.target is torch.ops.aten.clone.default
                and first_user.args==(node,)
                and first_user.kwargs=={'memory_format':torch.contiguous_format}
                and isinstance(first_user.meta.get('val'),torch.Tensor)
                and first_user.meta['val'].is_contiguous() else None)
        created=packed is None
        if created:
            with exported.graph.inserting_after(node):
                packed=exported.graph.call_function(torch.ops.aten.clone.default,(node,),
                                                    {'memory_format':torch.contiguous_format})
            packed.meta=dict(node.meta);packed.meta['val']=value.contiguous()
            packed.meta.pop('tclmachine_layout_skip_reason',None)
            packed.meta['tclmachine_layout_boundary']={'source':node.name,'logical_stride':list(value.stride())}
        redirected=[user for user in users if user is not packed]
        for user in redirected:user.replace_input_with(node,packed)
        first=node
        region=None
        max_ops=8
        for _ in range(max_ops-1):  # Leave one operation for the copy.
            try:
                candidate=collect_layout(first,max_ops=max_ops)
            except (ValueError, KeyError):
                candidate=None
            if candidate is not None and packed in candidate['consumed']:
                region=candidate
                break
            if not first.args or not isinstance(first.args[0],torch.fx.Node):
                break
            previous=first.args[0]
            if len(previous.users)!=1:break
            try:operation=_operation(previous,torch)
            except (ValueError,KeyError):break
            if operation is None:break
            first=previous
        if region is None:
            for user in redirected:user.replace_input_with(packed,node)
            if created:exported.graph.erase_node(packed)
            source=(first.args[0].meta.get('val') if first.args and isinstance(first.args[0],torch.fx.Node)
                    else None)
            reason='unpacked_source' if isinstance(source,torch.Tensor) and not source.is_contiguous() else 'region_not_closed'
            return reason,False
        if not redirected:
            return None,False
        # Propagate the explicit dense boundary through value-only descendants.
        previous,reason=refresh(packed,node,value.fake_mode)
        if reason is None and any(metadata(output.meta.get('val'))!=contract for output,contract in escaping_layouts.items()):
            reason='escaping_output_layout'
        if reason is None:return None,True
        for user in redirected:user.replace_input_with(packed,node)
        for changed,(old_metadata,old_env,old_target) in previous.items():
            changed.target=old_target
            changed.meta.clear();changed.meta.update(old_metadata)
            propagator.env[changed]=old_env
        if created:
            exported.graph.erase_node(packed);propagator.env.pop(packed,None);order.pop(packed,None)
        return reason,False
    def consumer_reason(node):return _value_consumer_reason(node,value_ops)
    for node in list(exported.graph.nodes):
        value=node.meta.get('val')
        if (node.op!='call_function' or not isinstance(value,torch.Tensor)
                or value.layout!=torch.strided or value.device.type!='cpu'
                or value.dtype not in (torch.bfloat16,torch.float32,torch.int32)
                or value.requires_grad or value.is_contiguous()
                or not node.users or any(type(n) is not int or n<1 for n in value.shape)):
            continue
        users=list(node.users)
        try:
            if _operation(node,torch) is None:continue
        except (ValueError,KeyError):continue
        node.meta.pop('tclmachine_layout_skip_reason',None)
        if not all(consumer_reason(user) is None for user in users):
            reason=layout_frontier_reason(node,consumer_reason)
            if reason is not None:
                node.meta['tclmachine_layout_skip_reason']=reason
                continue
        # FakeTensor metadata only; no real activation allocation/evaluation.
        from torch._subclasses.fake_tensor import FakeTensor
        if not isinstance(value,FakeTensor):continue
        reason,rewritten=pack(node,users)
        if reason is not None:
            node.meta['tclmachine_layout_skip_reason']=reason
            continue
        changed|=rewritten
    if changed:
        exported.graph.lint();exported.graph_module.recompile();exported.validate()
    return exported


def normalize_static_splits(exported):
    """Expose static split and unbind consumers as ordinary slices or selects.

    Only closed tuple consumers and static positive chunks are rewritten. This
    is value/layout normalization; global mutation/alias guards remain in force.
    """
    import operator
    import torch
    from .tcl_layout import _dim
    changed=0
    for node in list(exported.graph.nodes):
        target=str(node.target)
        if node.op!='call_function' or target not in ('aten.split.Tensor','aten.split_with_sizes.default','aten.unbind.int'):
            continue
        unbind = target == 'aten.unbind.int'
        arity = (1, 2) if unbind else (2, 3)
        if len(node.args) not in arity or not isinstance(node.args[0],torch.fx.Node):continue
        attrs=dict(node.kwargs)
        if len(node.args)==arity[-1]:
            if 'dim' in attrs:continue
            attrs['dim']=node.args[-1]
        if set(attrs)-{'dim'}:continue
        source=node.args[0];value=source.meta.get('val')
        if not isinstance(value,torch.Tensor) or any(type(n) is not int or n<=0 for n in value.shape):continue
        try:dim=_dim(attrs.get('dim',0),value.ndim)
        except ValueError:continue
        size=value.shape[dim]
        if unbind:
            if size>256:continue
            sizes=[1]*size
        elif target=='aten.split.Tensor':
            chunks=node.args[1]
            if type(chunks) is not int or chunks<=0:continue
            sizes=[min(chunks,size-start) for start in range(0,size,chunks)]
        else:
            chunks=node.args[1]
            if not isinstance(chunks,(tuple,list)) or any(type(n) is not int or n<=0 for n in chunks):continue
            sizes=list(chunks)
            if sum(sizes)!=size:continue
        if not sizes or len(sizes)>256 or not node.users:continue
        # Push the select through a static permute so split branches can pack
        # directly from the original input without copying the full Q/K/V tensor.
        permutation = None
        if unbind and source.target is torch.ops.aten.permute.default and len(source.args) == 2 and not source.kwargs:
            parent, dims = source.args
            if (isinstance(parent, torch.fx.Node) and isinstance(parent.meta.get('val'), torch.Tensor)
                    and parent.meta['val'].ndim == value.ndim and isinstance(dims, (list, tuple))
                    and len(dims) == value.ndim
                    and all(type(axis) is int and -value.ndim <= axis < value.ndim for axis in dims)):
                normalized = [axis % value.ndim for axis in dims]
                if len(set(normalized)) == value.ndim:
                    permutation = normalized
        replacements=[]
        for user in node.users:
            if (user.op!='call_function' or user.target is not operator.getitem or user.kwargs
                    or len(user.args)!=2 or user.args[0] is not node or type(user.args[1]) is not int
                    or not -len(sizes)<=user.args[1]<len(sizes)):break
            index=user.args[1]%len(sizes);start=sum(sizes[:index]);shape=list(value.shape);shape[dim]=sizes[index]
            if unbind:del shape[dim]
            result=user.meta.get('val')
            if not isinstance(result,torch.Tensor) or list(result.shape)!=shape or result.dtype!=value.dtype:break
            replacements.append((user,start,start+sizes[index]))
        else:
            for user,start,end in replacements:
                if permutation is not None:
                    axis = permutation[dim]
                    with exported.graph.inserting_before(user):
                        selected = exported.graph.call_function(torch.ops.aten.select.int, (parent, axis, start))
                    selected.meta = dict(user.meta)
                    selected.meta.pop('tensor_meta', None)
                    selected.meta['val'] = parent.meta['val'].select(axis, start)
                    user.target = torch.ops.aten.permute.default
                    user.args = (selected, [index - int(index > axis) for index in permutation if index != axis])
                elif unbind:
                    user.target = torch.ops.aten.select.int
                    user.args = (source, dim, start)
                else:
                    user.target = torch.ops.aten.slice.Tensor
                    user.args = (source, dim, start, end, 1)
                user.kwargs={}
            exported.graph.erase_node(node);changed+=1
            if permutation is not None and not source.users:
                exported.graph.erase_node(source)
    if changed:
        exported.graph.lint();exported.graph_module.recompile();exported.validate()
    return changed
