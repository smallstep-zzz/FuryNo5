"""Graph rewrites chosen by the Semantic Pattern Registry (`graph_rewrite` lowerings).

Each rewrite runs on the pre-decomposition ExportedProgram, uses the registry's own
matcher to find the pattern, and changes the graph only when the exact conditions hold.
All three are checkable on CPU against the original graph; none needs the NPU to be
numerically examined, but whether they are *faster* on RNGD still needs the NPU.

    cast_roundtrip  BF16 -> FP32 -> BF16 with nothing between: dropped (exact identity)
    qkv_fusion      three linears of one input feeding one attention: one linear + split
    gqa_kv          HF repeat_kv copies in front of SDPA: SDPA(enable_gqa=True) on the heads

Every function returns ``{'rewritten': n, 'skipped': {reason: n}}``.
"""
import operator


def _run(exported, pattern):
    from .semantic_ir import recognize
    return recognize(exported, patterns=[pattern]).nodes


def _skip(receipt, reason):
    receipt['skipped'][reason] = receipt['skipped'].get(reason, 0) + 1


def _receipt():
    return {'rewritten': 0, 'skipped': {}}


def _drop_asserts(node):
    for user in list(node.users):
        if 'assert_tensor_metadata' in str(user.target):
            user.graph.erase_node(user)


def remove_cast_roundtrip(exported):
    receipt = _receipt()
    for found in _run(exported, 'layout.cast_roundtrip'):
        inner, outer = found.match.nodes
        if set(inner.kwargs) - {'dtype'} or set(outer.kwargs) - {'dtype'}:
            _skip(receipt, 'cast carries layout/device arguments'); continue
        outer.replace_all_uses_with(found.match.inputs['input'], delete_user_cb=lambda u: 'assert_tensor_metadata' not in str(u.target))
        for node in (outer, inner):
            _drop_asserts(node)
            node.graph.erase_node(node)
        receipt['rewritten'] += 1
    return receipt


def _weight_param(exported, node):
    """(state-dict key, tensor) when ``node`` is a parameter placeholder, else None."""
    key = exported.graph_signature.inputs_to_parameters.get(getattr(node, 'name', None))
    return None if key is None else (key, exported.state_dict[key])


def _add_param(exported, new_name, tensor, reference):
    """Add one parameter placeholder (before the user inputs) and register it in the signature."""
    import torch
    from torch.export.graph_signature import InputKind, InputSpec, TensorArgument
    graph, specs = exported.graph, exported.graph_signature.input_specs
    names = {n.name for n in graph.nodes}
    key = base = new_name
    while key in exported.state_dict or base in names:
        base = key = key + '_'
    index = next(i for i, s in enumerate(specs) if s.kind == InputKind.USER_INPUT)
    anchor = [n for n in graph.nodes if n.op == 'placeholder'][index]
    with graph.inserting_before(anchor):
        placeholder = graph.placeholder(base)
    with reference.meta['val'].fake_mode:
        placeholder.meta['val'] = torch.empty(tensor.shape, dtype=tensor.dtype)
    specs.insert(index, InputSpec(InputKind.PARAMETER, TensorArgument(base), key))
    exported.state_dict[key] = torch.nn.Parameter(tensor, requires_grad=False)
    return placeholder


def _remove_params(exported, old_nodes):
    """Drop replaced parameters from graph, signature and state dict so they are not shipped twice."""
    specs, stale = exported.graph_signature.input_specs, {n.name: n for n in old_nodes}
    for position in reversed(range(len(specs))):
        spec = specs[position]
        if getattr(spec.arg, 'name', None) in stale:
            del exported.state_dict[spec.target]
            exported.graph.erase_node(stale[spec.arg.name])
            del specs[position]


def fuse_qkv(exported):
    import torch
    aten = torch.ops.aten
    receipt, graph, count = _receipt(), exported.graph, 0
    for found in _run(exported, 'attention.qkv_projection'):
        if found.match.attrs.get('form') != 'three_linears':
            continue
        linears = found.match.nodes
        ok = all(n.target == aten.linear.default and not n.kwargs for n in linears)
        if not ok:
            _skip(receipt, 'projection is not aten.linear'); continue
        x = linears[0].args[0]
        parts = [(n.args[1], n.args[2] if len(n.args) > 2 else None) for n in linears]
        if len({p[1] is None for p in parts}) != 1:
            _skip(receipt, 'only some projections have a bias'); continue
        params = [_weight_param(exported, w) for w, _ in parts]
        biases = [None if b is None else _weight_param(exported, b) for _, b in parts]
        if (None in params or any(b is None and p[1] is not None for p, b in zip(parts, biases))
                or any(len(w.users) != 1 for w, _ in parts) or any(b is not None and len(b.users) != 1 for _, b in parts)
                or len({p[1].shape[1] for p in params}) != 1 or len({p[1].dtype for p in params}) != 1):
            _skip(receipt, 'weights are not private parameters of one width'); continue
        torch_cat = torch.cat([p[1].detach() for p in params], 0)
        sizes = [p[1].shape[0] for p in params]
        weights = [w for w, _ in parts]
        first = min(linears, key=lambda n: list(graph.nodes).index(n))
        old = list(weights)
        args = [x, _add_param(exported, f'_fury_qkv_weight_{count}', torch_cat, weights[0])]
        if parts[0][1] is not None:
            bias_nodes = [b for _, b in parts]
            old += bias_nodes
            args.append(_add_param(exported, f'_fury_qkv_bias_{count}', torch.cat([b[1].detach() for b in biases], 0), bias_nodes[0]))
        with graph.inserting_before(first):
            fused = graph.call_function(aten.linear.default, tuple(args))
            split = graph.call_function(aten.split_with_sizes.default, (fused, sizes, -1))
            outputs = [graph.call_function(operator.getitem, (split, i)) for i in range(3)]
        for linear, out in zip(linears, outputs):
            out.meta = dict(linear.meta)
            linear.replace_all_uses_with(out)
            graph.erase_node(linear)
        _remove_params(exported, old)
        count += 1
        receipt['rewritten'] += 1
    return receipt


def _repeat_source(node):
    """K/V before HF repeat_kv: the tensor that was unsqueezed on dim 2, expanded and merged."""
    import torch
    from .semantic_patterns import is_call, shape
    expand = node
    for _ in range(6):
        if is_call(expand, 'aten.expand.default'):
            break
        if not hasattr(expand, 'args') or not expand.args or not hasattr(expand.args[0], 'op') or expand.op != 'call_function':
            return None
        expand = expand.args[0]
    else:
        return None
    unsqueeze = expand.args[0]
    if not is_call(unsqueeze, 'aten.unsqueeze.default') or unsqueeze.args[1] != 2:
        return None
    base, merged = unsqueeze.args[0], shape(node)
    before = shape(base)
    if not before or not merged or len(before) != 4 or len(merged) != 4 or merged[0] != before[0] or merged[2:] != before[2:]:
        return None
    if merged[1] % before[1]:
        return None
    return base


def drop_kv_repeat(exported):
    receipt, graph = _receipt(), exported.graph
    for found in _run(exported, 'attention'):
        attrs = found.match.attrs
        node = found.match.output
        if attrs['form'] != 'aten_sdpa' or attrs['kind'] not in ('GQA', 'MQA') or attrs['kv_expansion'] != 'repeat_kv':
            continue
        if node.kwargs.get('enable_gqa') or (len(node.args) > 7 and node.args[7]):
            continue
        key, value = _repeat_source(node.args[1]), _repeat_source(node.args[2])
        if key is None or value is None:
            _skip(receipt, 'K/V expansion is not the unsqueeze/expand/reshape repeat_kv form'); continue
        node.args = (node.args[0], key, value) + tuple(node.args[3:])
        node.kwargs = {**node.kwargs, 'enable_gqa': True}
        receipt['rewritten'] += 1
    graph.eliminate_dead_code()
    return receipt


REWRITES = {'cast_roundtrip': remove_cast_roundtrip, 'qkv_fusion': fuse_qkv, 'gqa_kv': drop_kv_repeat}
ORDER = ('cast_roundtrip', 'qkv_fusion', 'gqa_kv')


def run(exported, names):
    unknown = set(names) - set(REWRITES)
    if unknown:
        raise ValueError('Unknown graph rewrite(s): ' + ', '.join(sorted(unknown)) + '; choose from ' + ', '.join(ORDER))
    receipt = {name: REWRITES[name](exported) for name in ORDER if name in names}
    if receipt:
        exported.graph.lint()
        exported.graph_module.recompile()
    return receipt
