"""Inference capture and narrowly scoped public normalization of grad-mode graphs."""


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


def normalize_exported(exported):
    """Inline grad-mode graphs and functionalize mutations; retain state semantics.

    An empty decomposition table functionalizes/inlines these wrappers without
    opting into the default decomposition set. Qualified layer norm uses its
    explicit public decomposition; contractions remain intact.
    Remaining attributes are deliberately retained for the binding owner's guard.
    """
    import torch
    if not isinstance(exported,torch.export.ExportedProgram):
        raise TypeError('normalize_exported requires a torch.export.ExportedProgram')
    from .export import normalize_metadata_assertions
    normalize_metadata_assertions(exported)
    normalize_integer_identities(exported)
    exported=normalize_layer_norm(exported)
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
    return materialize_value_inputs(_eval_dropout(normalize_layer_norm(normalized)))


def capture_for_export(model,inputs):
    """Capture inference only; do not mutate training flags, weights or source config."""
    import torch
    if isinstance(model,torch.export.ExportedProgram):return normalize_exported(model)
    with torch.no_grad():
        exported=torch.export.export(model,tuple(inputs),strict=False)
    return normalize_exported(exported)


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


def materialize_value_inputs(exported):
    """Explicit NPU layout boundaries, only before value-oriented dense consumers.

    Reuse the existing closed layout TCL path. Never change escaping views,
    unknown/stride-sensitive consumers, external ABI strides or mutation rules.
    This is a metadata graph rewrite, not a host tensor copy.
    """
    import torch
    from .pointwise_rules import TARGETS
    from .reduction_rules import TARGETS as REDUCTIONS
    from .aten import RULES
    from .graph_layout import _operation,collect_layout
    value_ops=set(TARGETS)|set(REDUCTIONS)|set(RULES)|{'aten.conv1d.default','aten.convolution.default'}
    changed=False
    for node in list(exported.graph.nodes):
        value=node.meta.get('val')
        if (node.op!='call_function' or not isinstance(value,torch.Tensor)
                or value.layout!=torch.strided or value.device.type!='cpu'
                or value.dtype not in (torch.bfloat16,torch.float32)
                or value.requires_grad or value.is_contiguous()
                or not node.users or any(type(n) is not int or n<1 for n in value.shape)):
            continue
        users=list(node.users)
        try:
            if _operation(node,torch) is None:continue
        except (ValueError,KeyError):continue
        def eligible(user):
            result=user.meta.get('val')
            return (user.op=='call_function' and str(user.target) in value_ops
                    and not getattr(getattr(user.target,'_schema',None),'is_mutable',True)
                    and isinstance(result,torch.Tensor))
        if not all(eligible(user) for user in users):continue
        # FakeTensor metadata only; no real activation allocation/evaluation.
        from torch._subclasses.fake_tensor import FakeTensor
        if not isinstance(value,FakeTensor):continue
        with exported.graph.inserting_after(node):
            packed=exported.graph.call_function(torch.ops.aten.clone.default,(node,),
                                                {'memory_format':torch.contiguous_format})
        packed.meta=dict(node.meta);packed.meta['val']=value.contiguous()
        packed.meta['tclmachine_layout_boundary']={'source':node.name,'logical_stride':list(value.stride())}
        for user in users:user.replace_input_with(node,packed)
        # Accept only a region the existing layout emitter can actually admit;
        # do not add a new failing clone after an unsupported/strided producer.
        first=node
        while first.args and isinstance(first.args[0],torch.fx.Node):
            previous=first.args[0]
            if len(previous.users)!=1:break
            try:operation=_operation(previous,torch)
            except (ValueError,KeyError):break
            if operation is None:break
            first=previous
        try:region=collect_layout(first)
        except ValueError:region=None
        if region is None or region['last'] is not packed:
            for user in users:user.replace_input_with(packed,node)
            exported.graph.erase_node(packed)
            continue
        changed=True
        # Value-only consumers can preserve a noncanonical layout in eager
        # metadata. Recompute downstream metadata after inserting the explicit
        # boundary instead of treating that inherited layout as another gap.
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp
        placeholders=[n.meta['val'] for n in exported.graph.nodes if n.op=='placeholder']
        FakeTensorProp(exported.graph_module, mode=value.fake_mode).propagate_dont_convert_inputs(*placeholders)
    if changed:
        exported.graph.lint();exported.graph_module.recompile();exported.validate()
    return exported
