"""Fold weight-only subgraphs of an exported model into constants before coarse capture.

Models often recompute values from parameters and static shapes on every call:
position embeddings resized with bicubic/linear interpolation, relative-position
tables indexed by ``arange`` coordinates, embeddings looked up with constant ids.
Those regions depend on no user input, and the official SDK rejects several of
their ops (``_upsample_bicubic2d_aa``, integer ``index``). Evaluating them once on
CPU keeps every value bit-identical while the compiled graph only sees the result.

Only a subgraph that contains a computing op is folded: a parameter reached through
layout ops alone (view, permute, cast, ...) stays a parameter, so weight casting and
tiling rules still see the original weight.
"""


def _layout_ops(torch):
    aten = torch.ops.aten
    names = ('view', '_unsafe_view', 'reshape', 'permute', 't', 'transpose', 'expand', 'unsqueeze',
             'squeeze', 'contiguous', 'clone', '_to_copy', 'to', 'detach', 'alias', 'slice', 'select',
             'flatten', 'lift_fresh_copy', '_assert_tensor_metadata')
    return {getattr(getattr(aten, n), o) for n in names if hasattr(aten, n)
            for o in getattr(aten, n).overloads()}


def _nondeterministic(node):
    name = str(node.target)
    return any(word in name for word in ('rand', 'bernoulli', 'dropout', 'normal', 'uniform', 'empty'))


def fold_weight_constants(exported, inputs, *, max_bytes=256 * 1024**2):
    """Return ``(program, report)``: ``exported`` with input-independent computing regions folded.

    ``inputs`` are the example inputs the program was exported with. A folded value larger
    than ``max_bytes`` stays in the graph (a broadcast mask can outgrow its sources).
    """
    import torch
    import torch.fx as fx
    gm = exported.module()
    layout = _layout_ops(torch)
    const, heavy = set(), set()
    for node in gm.graph.nodes:
        if node.op == 'get_attr':
            const.add(node)
        elif (node.op == 'call_function' and not _nondeterministic(node)
              and all(arg in const for arg in node.all_input_nodes)):
            const.add(node)
            if node.target not in layout or any(arg in heavy for arg in node.all_input_nodes):
                heavy.add(node)
    roots = [n for n in gm.graph.nodes if n in heavy and any(u not in const for u in n.users)]
    report = {'folded': [], 'kept_large': []}
    if not roots:
        return exported, report

    values = {}

    class Record(fx.Interpreter):
        def run_node(self, node):
            result = super().run_node(node)
            if node in roots:
                values[node] = result
            return result

    with torch.no_grad():
        Record(gm).run(*inputs)
    for index, node in enumerate(roots):
        value = values.get(node)
        if not isinstance(value, torch.Tensor):
            continue
        if value.numel() * value.element_size() > max_bytes:
            report['kept_large'].append(node.name)
            continue
        name = f'_folded_constant_{index}'
        gm.register_buffer(name, value.detach().clone().contiguous())
        with gm.graph.inserting_before(node):
            attr = gm.graph.get_attr(name)
        attr.meta.update(node.meta)
        node.replace_all_uses_with(attr)
        report['folded'].append(dict(node=node.name, target=str(node.target), shape=list(value.shape),
                                     dtype=str(value.dtype).removeprefix('torch.')))
    # metadata checks on input-independent values would keep the folded chain alive
    check = getattr(torch.ops.aten, '_assert_tensor_metadata', None)
    checks = {getattr(check, o) for o in check.overloads()} if check is not None else set()
    for node in [n for n in gm.graph.nodes if n in const and not n.users and n.target in checks]:
        gm.graph.erase_node(node)
    gm.graph.eliminate_dead_code()
    used = {str(n.target) for n in gm.graph.nodes if n.op == 'get_attr'}
    # drop parameters only the folded regions read, so the new program does not carry them
    for name in [n for n, _ in list(gm.named_parameters()) + list(gm.named_buffers()) if n not in used]:
        owner, _, leaf = name.rpartition('.')
        module = gm.get_submodule(owner) if owner else gm
        delattr(module, leaf)
    gm.recompile()
    program = torch.export.export(gm, tuple(inputs), strict=False)
    return program, report
