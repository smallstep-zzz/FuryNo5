"""Materialize reshape/view inputs that come from transpose/permute before SDK compilation."""


def _merges_dims(src_shape, out_shape):
    # A view that merges real dims of a permuted tensor is the case the SDK re-decomposes
    # into a different layout. Adding or removing size-1 dims is not.
    src = [d for d in src_shape if d != 1]
    out = [d for d in out_shape if d != 1]
    return len(out) < len(src)


def materialize_reshape_inputs(exported):
    """Insert a contiguous copy before a view/reshape/flatten that merges dims of a transpose/permute.

    The SDK re-decomposes ops such as scaled-dot-product attention into a
    different physical layout than the CPU capture, so a captured reshape that was
    viewable can become an invalid view. A contiguous copy keeps every value and
    makes the reshape layout-independent. Returns the number of inserted copies.
    """
    import torch
    aten = torch.ops.aten
    layout_ops = {aten.transpose.int, aten.permute.default}
    # flatten() is exported as aten.flatten.using_ints and later decomposed to a view; both
    # are non-contiguous views when fed by transpose/permute.
    view_ops = {aten.reshape.default, aten.view.default, aten.flatten.using_ints}
    graph, changed = exported.graph, 0
    for node in list(graph.nodes):
        if (node.op != 'call_function' or node.target not in view_ops or not node.args
                or not isinstance(node.args[0], torch.fx.Node)
                or node.args[0].op != 'call_function' or node.args[0].target not in layout_ops):
            continue
        source = node.args[0]
        value = source.meta.get('val')
        out = node.meta.get('val')
        if value is None or out is None or not _merges_dims(value.shape, out.shape):
            continue
        with graph.inserting_before(node):
            copy = graph.call_function(aten.clone.default, (source,), {'memory_format': torch.contiguous_format})
        copy.meta['val'] = value.clone(memory_format=torch.contiguous_format)
        node.args = (copy, *node.args[1:])
        changed += 1
    if changed:
        graph.lint()
        exported.graph_module.recompile()
        exported.validate()
    return changed
