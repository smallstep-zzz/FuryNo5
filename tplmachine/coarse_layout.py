"""Materialize reshape inputs that come from transpose/permute before SDK compilation."""


def materialize_reshape_inputs(exported):
    """Insert a contiguous copy before ``aten.reshape`` fed by transpose/permute.

    The SDK re-decomposes ops such as scaled-dot-product attention into a
    different physical layout than the CPU capture, so a captured reshape that was
    viewable can become an invalid view. A contiguous copy keeps every value and
    makes the reshape layout-independent. Returns the number of inserted copies.
    """
    import torch
    aten = torch.ops.aten
    layout_ops = {aten.transpose.int, aten.permute.default}
    graph, changed = exported.graph, 0
    for node in list(graph.nodes):
        if (node.op != 'call_function' or node.target != aten.reshape.default or not node.args
                or not isinstance(node.args[0], torch.fx.Node)
                or node.args[0].op != 'call_function' or node.args[0].target not in layout_ops):
            continue
        source = node.args[0]
        value = source.meta.get('val')
        if value is None:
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
