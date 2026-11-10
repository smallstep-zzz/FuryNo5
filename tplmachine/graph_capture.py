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
    return exported.run_decompositions({torch.ops.aten.dropout.default:identity})


def normalize_exported(exported):
    """Inline grad-mode graphs and functionalize mutations; retain state semantics.

    An empty decomposition table functionalizes/inlines these wrappers without
    opting into the default decomposition set (e.g. splitting linear/layer norm).
    Remaining attributes are deliberately retained for the binding owner's guard.
    """
    import torch
    if not isinstance(exported,torch.export.ExportedProgram):
        raise TypeError('normalize_exported requires a torch.export.ExportedProgram')
    attrs=[n for n in exported.graph.nodes if n.op=='get_attr']
    mutable=any(n.op=='call_function' and getattr(getattr(n.target,'_schema',None),'is_mutable',False)
                for n in exported.graph.nodes)
    if not attrs and not mutable:return _eval_dropout(exported)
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
    return _eval_dropout(normalized)


def capture_for_export(model,inputs):
    """Capture inference only; do not mutate training flags, weights or source config."""
    import torch
    if isinstance(model,torch.export.ExportedProgram):return normalize_exported(model)
    with torch.no_grad():
        exported=torch.export.export(model,tuple(inputs),strict=False)
    return normalize_exported(exported)
