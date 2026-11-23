"""Split graph nodes whose single kernel the compiler rejects.

export_model first compiles every node as one kernel. When furiosa-tcc
deterministically rejects one (e.g. "Inconsistent tensor group offsets"), only
that node is re-planned as smaller exact pieces and compiled again: level 1
splits it in halves, level 2 in quarters, level 3 in eighths. Kernels that
compiled stay whole and come from the kernel cache on the retry.

Pieces are exact: a multi-axis constant pad becomes one pad per axis, and other
supported nodes are cut along an axis whose output rows are independent
(channels of a pad or pool, rows of a matmul), then concatenated.
"""
import torch

MAX_LEVEL = 3
ORIGIN = 'furyno5_split_origin'


def origin(node):
    return node.meta.get(ORIGIN, node.name)


def _pad_attrs(node):
    from .constant_padding import padding_request
    (source,), attrs = padding_request(node)
    return source, list(attrs['padding']), attrs['value']


def _independent(node):
    """(per-input axes or None to pass whole, output axis) for a node cut along independent rows."""
    aten, target = torch.ops.aten, node.target
    out = node.meta.get('val')
    if not isinstance(out, torch.Tensor):
        return None
    if str(target) in ('aten.constant_pad_nd.default', 'aten.pad.default'):
        _, padding, _ = _pad_attrs(node)
        padded = {out.ndim - 1 - i for i in range(len(padding) // 2) if padding[2*i] or padding[2*i+1]}
        free = [d for d in range(out.ndim) if d not in padded and out.shape[d] > 1]
        return ([free[0]], free[0]) if free else None
    if target == aten.max_pool2d.default and out.ndim == 4:
        return [1], 1
    if target in (aten.clone.default, aten._to_copy.default):
        # A layout copy: every output element reads the same input position.
        free = [d for d in range(out.ndim) if out.shape[d] > 1]
        return ([free[0]], free[0]) if free else None
    if target in (aten.mm.default, aten.bmm.default, aten.matmul.default):
        return [out.ndim - 2, None], out.ndim - 2
    if target == aten.linear.default and out.ndim >= 2:
        # Output rows (tokens) are independent: sliced input, whole weight and bias.
        return [out.ndim - 2, None, None], out.ndim - 2
    if target == aten.conv2d.default and out.ndim == 4:
        # Output channels are independent when groups == 1: whole input, sliced weight and bias.
        groups = node.args[6] if len(node.args) > 6 else node.kwargs.get('groups', 1)
        if groups == 1:
            return [None, 0, 0], 1
    return None


def _bounds(size, parts):
    """Chunk boundaries; chunks are multiples of 8 when the axis allows it."""
    step = -(-size // parts)
    if size >= 8 * parts:
        step = -(-step // 8) * 8
    edges = list(range(0, size, step)) + [size]
    return list(zip(edges[:-1], edges[1:]))


def _emit(graph, node, target, args, val):
    new = graph.call_function(target, args)
    new.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
    new.meta['val'] = val
    new.meta[ORIGIN] = origin(node)
    return new


def _cut(graph, node, parts):
    """Replace node by `parts` independent pieces concatenated; return the result node or None."""
    aten = torch.ops.aten
    plan = _independent(node)
    if plan is None:
        return None
    axes, out_axis = plan
    out = node.meta['val']
    pieces, vals = [], []
    tensor_args = [a for a in node.args if isinstance(a, torch.fx.Node)]
    for begin, end in _bounds(out.shape[out_axis], parts):
        args, sliced = list(node.args), list(node.args)
        k = 0
        for i, a in enumerate(node.args):
            if not isinstance(a, torch.fx.Node):
                continue
            axis = axes[k] if k < len(axes) else None
            k += 1
            if axis is None:
                sliced[i] = a.meta['val']
                continue
            val = aten.slice.Tensor(a.meta['val'], axis, begin, end)
            args[i] = _emit(graph, node, aten.slice.Tensor, (a, axis, begin, end), val)
            sliced[i] = val
        val = node.target(*sliced, **node.kwargs)
        piece = graph.call_function(node.target, tuple(args), dict(node.kwargs))
        piece.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
        piece.meta.update({'val': val, ORIGIN: origin(node)})
        pieces.append(piece)
        vals.append(val)
    if len(pieces) < 2 or not tensor_args:
        for p in reversed(pieces):
            graph.erase_node(p)
        return None
    return _emit(graph, node, aten.cat.default, (pieces, out_axis), aten.cat.default(vals, out_axis))


def _split_pad_sides(graph, node):
    """Chain one constant pad per padded side; None when only one side is padded.

    One-sided pads matter: TCC rejects a 160-row BF16 pad of 1 on both sides of H
    ("Inconsistent tensor group offsets", YOLO11n) but compiles each side alone."""
    aten = torch.ops.aten
    try:
        source, padding, value = _pad_attrs(node)
    except ValueError:
        return None
    sides = [i for i, p in enumerate(padding) if p]
    if len(sides) < 2:
        return None
    current, val = source, source.meta['val']
    for i in sides:
        single = [0] * i + [padding[i]] + [0] * (i % 2 == 0)
        val = aten.constant_pad_nd.default(val, single, value)
        current = _emit(graph, node, aten.constant_pad_nd.default, (current, single, value), val)
    return current


def _conv_padding(node):
    """(ph, pw) of a conv2d with static nonzero padding, else None."""
    pad = node.args[4] if len(node.args) > 4 else node.kwargs.get('padding', 0)
    pad = [pad, pad] if isinstance(pad, int) else list(pad) if isinstance(pad, (list, tuple)) else None
    if pad is None or len(pad) != 2 or not all(isinstance(p, int) for p in pad) or not any(pad):
        return None
    return pad


def _hoist_conv_padding(graph, node, level):
    """conv2d(x, padding=p) -> conv2d(pad(x, p), padding=0), the pad split one side at a time.

    TCC rejects some padded 3x3 BF16 convs ("Inconsistent tensor group offsets", YOLO11n
    40x40x64) at any output-channel cut, but compiles the same conv on a pre-padded input.
    Deeper levels also cut the hoisted pads and the conv's output channels."""
    aten = torch.ops.aten
    ph, pw = _conv_padding(node)
    x = node.args[0]
    padding = [pw, pw, ph, ph]
    with graph.inserting_before(node):
        pad = _emit(graph, node, aten.constant_pad_nd.default, (x, padding, 0.),
                    aten.constant_pad_nd.default(x.meta['val'], padding, 0.))
    source = split_node(graph, pad, level)
    if source is None:
        source = pad
    else:
        graph.erase_node(pad)
    args = list(node.args)
    args[0], args[4] = source, [0, 0]
    with graph.inserting_before(node):
        conv = graph.call_function(node.target, tuple(args), dict(node.kwargs))
        conv.meta = {k: v for k, v in node.meta.items() if k != 'tensor_meta'}
        conv.meta[ORIGIN] = origin(node)
        if level > 1:
            cut = _cut(graph, conv, 2 ** (level - 1))
            if cut is not None:
                graph.erase_node(conv)
                return cut
    return conv


def _pad_fp32_matmul(graph, node):
    """Zero-pad M and N of a rejected FP32 matmul to multiples of 128, then slice back.

    Exact: padded rows/columns only produce extra outputs that are discarded; every
    original product and its K reduction are unchanged. Returns None when not applicable.
    """
    aten = torch.ops.aten
    if node.target not in (aten.mm.default, aten.bmm.default, aten.matmul.default) or len(node.args) != 2:
        return None
    left, right = node.args
    a, b, out = left.meta.get('val'), right.meta.get('val'), node.meta.get('val')
    if not all(isinstance(v, torch.Tensor) and v.dtype == torch.float32 and v.ndim >= 2 for v in (a, b, out)):
        return None
    m, n = a.shape[-2], b.shape[-1]
    pm, pn = -(-m // 128) * 128 - m, -(-n // 128) * 128 - n
    if not (pm or pn) or (a.ndim != b.ndim):
        return None
    if pm:
        val = aten.constant_pad_nd.default(a, [0, 0, 0, pm], 0.0)
        left = _emit(graph, node, aten.constant_pad_nd.default, (left, [0, 0, 0, pm], 0.0), val); a = val
    if pn:
        val = aten.constant_pad_nd.default(b, [0, pn], 0.0)
        right = _emit(graph, node, aten.constant_pad_nd.default, (right, [0, pn], 0.0), val); b = val
    val = node.target(a, b)
    y = _emit(graph, node, node.target, (left, right), val)
    if pm:
        val = aten.slice.Tensor(val, val.ndim - 2, 0, m)
        y = _emit(graph, node, aten.slice.Tensor, (y, val.ndim - 2, 0, m), val)
    if pn:
        val = aten.slice.Tensor(val, val.ndim - 1, 0, n)
        y = _emit(graph, node, aten.slice.Tensor, (y, val.ndim - 1, 0, n), val)
    val = aten.clone.default(val, memory_format=torch.contiguous_format)
    return _emit_kw(graph, node, aten.clone.default, (y,), {'memory_format': torch.contiguous_format}, val)


def _emit_kw(graph, node, target, args, kwargs, val):
    new = graph.call_function(target, args, kwargs)
    new.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
    new.meta['val'] = val
    new.meta[ORIGIN] = origin(node)
    return new


def split_node(graph, node, level):
    """Rewrite one node into 2**level exact pieces (fewer when the shape is small).

    A rejected FP32 matmul is first zero-padded to 128-aligned M/N (level 1); deeper
    levels cut its rows as before."""
    if level == 1:
        with graph.inserting_before(node):
            padded = _pad_fp32_matmul(graph, node)
        if padded is not None:
            return padded
    if node.target == torch.ops.aten.conv2d.default and _conv_padding(node):
        return _hoist_conv_padding(graph, node, level)
    with graph.inserting_before(node):
        if str(node.target) in ('aten.constant_pad_nd.default', 'aten.pad.default'):
            chained = _split_pad_sides(graph, node)
            if chained is not None:
                # One pad per side; deeper levels also cut each pad along a free axis.
                if level > 1:
                    pads = [n for n in graph.nodes if n.meta.get(ORIGIN) == origin(node)
                            and n.target == torch.ops.aten.constant_pad_nd.default]
                    for pad in pads:
                        with graph.inserting_before(pad):
                            cut = _cut(graph, pad, 2 ** (level - 1))
                        if cut is not None:
                            pad.replace_all_uses_with(cut)
                            if chained is pad:
                                chained = cut
                            graph.erase_node(pad)
                return chained
        return _cut(graph, node, 2 ** level)


def split_failed_nodes(exported, levels):
    """levels maps node name -> split level (1..3). Returns applied changes."""
    graph, changes = exported.graph, []
    for node in list(graph.nodes):
        level = levels.get(node.name)
        if node.op != 'call_function' or not level:
            continue
        out = split_node(graph, node, level)
        if out is None:
            raise ValueError(f'no exact split rule for {node.target} ({node.name})')
        node.replace_all_uses_with(out)
        graph.erase_node(node)
        changes.append({'node': node.name, 'target': str(node.target), 'level': level})
    if changes:
        graph.eliminate_dead_code()
        graph.lint()
        exported.graph_module.recompile()
    return changes
