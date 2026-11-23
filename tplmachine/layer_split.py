"""Split layers that the rule check rejects, then plan again.

export_model first plans every layer whole. A large layer that compiles slowly
but is admitted stays whole. Only when admission fails (EXECUTION_RULE_GAP) is
the failing node traced back to the layer that owns it and that layer split:

* attention (unmasked scaled_dot_product_attention): independent head groups,
  halved on each retry, joined on the head axis;
* linear whose output is only read as last-axis pieces (fused QKV, SwiGLU
  gate/up): one linear per piece, using the matching rows of the weight.

Both splits are exact up to the order of BF16 rounding. Decisions are keyed by
stable node names, so the retry captures the same graph and applies them again.
"""
import torch

ORIGIN = 'furyno5_layer_origin'
MAX_LEVEL = 5
_PASS_THROUGH = ('aten.slice.Tensor', 'aten.split.Tensor', 'aten.split_with_sizes.default', 'getitem',
                 'aten.view.default', 'aten.reshape.default', 'aten.clone.default', 'aten.transpose.int',
                 'aten.silu.default', 'aten._to_copy.default', 'aten.unflatten.int', 'aten.mul.Tensor',
                 'aten.contiguous.default')


def origin(node):
    return node.meta.get(ORIGIN, node.name)


def _target(node):
    return getattr(node.target, '__name__', '') if node.target.__class__.__name__ == 'function' else str(node.target)


def _is_linear(node):
    return node.op == 'call_function' and node.target == torch.ops.aten.linear.default


def _is_attention(node):
    return node.op == 'call_function' and node.target == torch.ops.aten.scaled_dot_product_attention.default


def owning_layers(graph, failed_names, max_hops=8):
    """(layer key, max level) for the failing nodes: the node itself if attention, else the linear it reads."""
    by_name = {n.name: n for n in graph.nodes}
    keys = set()
    for name in failed_names:
        node = by_name.get(name)
        for _ in range(max_hops):
            if node is None or node.op != 'call_function':
                break
            if _is_attention(node):
                # Attention halves its head groups per level; a single head has nothing to split.
                q = node.args[0].meta.get('val') if isinstance(node.args[0], torch.fx.Node) else None
                if isinstance(q, torch.Tensor) and q.ndim == 4 and q.shape[1] > 1:
                    keys.add((origin(node), max(1, (q.shape[1] - 1).bit_length())))
                break
            if _is_linear(node):
                keys.add((origin(node), 1))  # one split: a linear per piece
                break
            reader = _cat_reader(node)
            if reader is not None:
                # A last-axis concat read only by a linear: tile both along tokens, halving per level.
                keys.add((origin(reader), MAX_LEVEL))
                break
            if _target(node) not in _PASS_THROUGH:
                break
            node = next((a for a in node.args if isinstance(a, torch.fx.Node)), None)
    return sorted(keys)


def _emit(graph, like, target, args, val, key):
    new = graph.call_function(target, tuple(args))
    new.meta = {k: v for k, v in like.meta.items() if k not in ('val', 'tensor_meta')}
    new.meta['val'] = val
    new.meta[ORIGIN] = key
    return new


def _pieces(linear):
    """[(consumer, start, end)] when every reader takes a last-axis piece of the output, else None."""
    out = linear.meta.get('val')
    if not isinstance(out, torch.Tensor):
        return None
    last, pieces = out.ndim - 1, []
    for user in linear.users:
        if user.target == torch.ops.aten.slice.Tensor:
            dim, start, end = (list(user.args[1:]) + [0, None, None])[:3]
            step = user.args[4] if len(user.args) > 4 else 1
            if dim % out.ndim != last or step != 1:
                return None
            size = out.shape[last]
            start = 0 if start is None else min(max(start + size if start < 0 else start, 0), size)
            end = size if end is None else min(max(end + size if end < 0 else end, 0), size)
            pieces.append((user, start, end))
        elif user.target in (torch.ops.aten.split_with_sizes.default, torch.ops.aten.split.Tensor):
            dim = user.args[2] if len(user.args) > 2 else 0
            if dim % out.ndim != last or any(u.target.__name__ != 'getitem' for u in user.users):
                return None
            size = out.shape[last]
            arg = user.args[1]
            sizes = list(arg) if isinstance(arg, (list, tuple)) else [min(arg, size - s) for s in range(0, size, arg)]
            edges = [sum(sizes[:i]) for i in range(len(sizes) + 1)]
            for item in user.users:
                i = item.args[1]
                pieces.append((item, edges[i], edges[i + 1]))
        else:
            return None
    return pieces or None


def _row_parameter(exported, param, start, end):
    """A new parameter holding rows [start, end) of a parameter placeholder.

    It is a real parameter (not an in-graph slice of a large weight), so original-checkpoint
    binding maps it to the same row block of the fused checkpoint tensor; nothing is copied
    into the package.
    """
    from torch.export.graph_signature import InputKind, InputSpec, TensorArgument
    signature = exported.graph_signature
    spec = next((s for s in signature.input_specs if s.kind == InputKind.PARAMETER
                 and getattr(s.arg, 'name', None) == param.name), None)
    if spec is None:
        raise ValueError(f'{param.name} is not a parameter placeholder')
    target = f'{spec.target}_rows_{start}_{end}'
    existing = next((s for s in signature.input_specs if s.target == target), None)
    if existing is not None:
        return next(n for n in exported.graph.nodes if n.op == 'placeholder' and n.name == existing.arg.name)
    value = exported.state_dict[spec.target].detach()[start:end].clone()
    exported.state_dict[target] = torch.nn.Parameter(value, requires_grad=False)
    first = next(iter(exported.graph.nodes))
    with exported.graph.inserting_before(first):
        node = exported.graph.placeholder(('p_' + target).replace('.', '_'))
    node.meta = {k: v for k, v in param.meta.items() if k not in ('val', 'tensor_meta')}
    node.meta['val'] = param.meta['val'][start:end].contiguous()
    signature.input_specs.insert(0, InputSpec(kind=InputKind.PARAMETER, arg=TensorArgument(name=node.name),
                                              target=target, persistent=None))
    return node


def _split_linear(exported, node, key):
    graph = exported.graph
    aten = torch.ops.aten
    pieces = _pieces(node)
    if pieces is None:
        return False
    x, weight = node.args[:2]
    bias = node.args[2] if len(node.args) > 2 else None
    for consumer, start, end in pieces:
        with graph.inserting_before(consumer):
            args = [x, _row_parameter(exported, weight, start, end)]
            if bias is not None:
                args.append(_row_parameter(exported, bias, start, end))
            val = consumer.meta['val'].contiguous()  # each piece is its own dense output
            piece = _emit(graph, node, aten.linear.default, args, val, f'{key}[{start}:{end}]')
        consumer.replace_all_uses_with(piece)
    for consumer, _, _ in pieces:
        parent = consumer.args[0]
        graph.erase_node(consumer)
        if parent is not node and not parent.users:
            graph.erase_node(parent)
    graph.erase_node(node)
    return True


def _split_attention(graph, node, key, level):
    aten = torch.ops.aten
    q, k, v = node.args[:3]
    extra = node.args[3:]
    if any(a is not None and a != 0.0 and a is not False for a in extra[:3]) or node.kwargs.get('attn_mask') is not None:
        return False
    shape = q.meta['val'].shape
    if len(shape) != 4:
        return False
    heads = shape[1]
    groups = min(heads, 1 << level)
    if groups <= 1:
        return False
    edges = [round(i * heads / groups) for i in range(groups + 1)]
    outs = []
    with graph.inserting_before(node):
        for a, b in zip(edges, edges[1:]):
            parts = []
            for t in (q, k, v):
                piece = _emit(graph, node, aten.slice.Tensor, (t, 1, a, b), t.meta['val'][:, a:b], f'{key}.h[{a}:{b}]')
                parts.append(_emit(graph, node, aten.clone.default, (piece,),
                                   piece.meta['val'].contiguous(), f'{key}.h[{a}:{b}]'))
            val = node.meta['val'][:, a:b].contiguous()
            sub = graph.call_function(node.target, tuple(parts) + tuple(extra), dict(node.kwargs))
            sub.meta = {m: x for m, x in node.meta.items() if m not in ('val', 'tensor_meta')}
            sub.meta['val'] = val
            sub.meta[ORIGIN] = key
            outs.append(sub)
        joined = _emit(graph, node, aten.cat.default, (outs, 1), node.meta['val'].contiguous(), key + '.join')
    node.replace_all_uses_with(joined)
    graph.erase_node(node)
    return groups


def _cat_reader(node):
    """The linear that is the only reader of this last-axis concat, else None."""
    if node.op != 'call_function' or node.target != torch.ops.aten.cat.default:
        return None
    out = node.meta.get('val')
    dim = node.args[1] if len(node.args) > 1 else node.kwargs.get('dim', 0)
    if not isinstance(out, torch.Tensor) or out.ndim < 2 or dim % out.ndim != out.ndim - 1 or len(node.users) != 1:
        return None
    user = next(iter(node.users))
    return user if _is_linear(user) and user.args[0] is node else None


def _split_concat_rows(exported, node, key, level):
    """linear(cat(parts, -1)) -> per token chunk: linear(cat(part chunks, -1)), joined on tokens."""
    aten, graph = torch.ops.aten, exported.graph
    cat = node.args[0]
    if _cat_reader(cat) is not node:
        return False
    out = node.meta['val']
    axis = out.ndim - 2
    tokens = out.shape[axis]
    chunks = min(tokens, 1 << level)
    edges = [round(i * tokens / chunks) for i in range(chunks + 1)]
    rows = []
    with graph.inserting_before(node):
        for a, b in zip(edges, edges[1:]):
            parts = []
            for part in cat.args[0]:
                view = _emit(graph, node, aten.slice.Tensor, (part, axis, a, b),
                             part.meta['val'].narrow(axis, a, b - a), f'{key}.t[{a}:{b}]')
                parts.append(_emit(graph, node, aten.clone.default, (view,),
                                   view.meta['val'].contiguous(), f'{key}.t[{a}:{b}]'))
            joined = _emit(graph, node, aten.cat.default, (parts, -1),
                           cat.meta['val'].narrow(axis, a, b - a).contiguous(), f'{key}.t[{a}:{b}]')
            rows.append(_emit(graph, node, aten.linear.default, (joined, *node.args[1:]),
                              out.narrow(axis, a, b - a).contiguous(), f'{key}.t[{a}:{b}]'))
        result = _emit(graph, node, aten.cat.default, (rows, axis), out.contiguous(), key + '.join')
    node.replace_all_uses_with(result)
    graph.erase_node(node)
    graph.erase_node(cat)
    return chunks


def split_layers(exported, decisions):
    """Apply {layer key: level} decisions; return [{layer, kind, level}] actually applied."""
    graph, applied = exported.graph, []
    for _ in range(4):  # pieces of a split linear may themselves be decided on
        changed = False
        for node in list(graph.nodes):
            if node.op != 'call_function':
                continue
            key = origin(node)
            level = decisions.get(key)
            if not level or any(a['layer'] == key for a in applied):
                continue
            groups = _is_attention(node) and _split_attention(graph, node, key, level)
            if groups:
                applied.append({'layer': key, 'kind': 'attention_heads', 'groups': groups})
                changed = True
            elif _is_linear(node) and _split_linear(exported, node, key):
                applied.append({'layer': key, 'kind': 'linear_pieces', 'level': level})
                changed = True
            elif _is_linear(node) and (chunks := _split_concat_rows(exported, node, key, level)):
                applied.append({'layer': key, 'kind': 'concat_token_chunks', 'chunks': chunks})
                changed = True
        if not changed:
            break
    if applied:
        graph.lint()
        exported.graph_module.recompile()
    return applied
