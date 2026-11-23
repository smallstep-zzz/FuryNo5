"""Lower fixed inference attention through the existing FP32 operator families."""

import os
from functools import lru_cache
from math import isfinite, prod, sqrt

from .concat_rules import build_concat, join_tiles
from .tcl_layout import _strides


def _tile_ranges(size, width):
    return tuple((start, min(start + width, size)) for start in range(0, size, width))


def lower_decoder_attention(exported, *, working_set_bytes=128 << 20):
    """Expose FP32 unit-scale batched scores and shared-RHS scoring contractions."""
    import torch
    from torch.fx import Node
    from torch.fx.node import map_arg

    from .fp32_contraction import build_fp32_contraction
    from .pointwise_rules import build_pointwise

    aten = torch.ops.aten
    graph = exported.graph
    changes = []

    def tensor(value):
        return (isinstance(value, torch.Tensor) and value.dtype == torch.float32
                and value.layout == torch.strided and value.device.type == 'cpu'
                and not value.requires_grad and all(type(n) is int and n > 0 for n in value.shape)
                and value.numel() * 4 <= 64 << 20)

    def spec(shape):
        return {'shape': shape, 'stride': _strides(shape), 'dtype': 'float32'}

    def padding_bias(value):
        if value.meta['val'].numel() > 1048576:
            return None, []
        views = []
        root = value
        while (root.op == 'call_function' and root.target in (
                aten.expand.default, aten.view.default, aten.reshape.default, aten._unsafe_view.default,
                aten.clone.default, aten.contiguous.default)
                and root.args and isinstance(root.args[0], Node)):
            views.append(root)
            root = root.args[0]
        # Scaling or arbitrary finite bias can change the fused accumulator's
        # rounding. This decomposition takes only a zero/-inf additive mask.
        if (root.target != aten.masked_fill.Scalar or len(root.args) != 3
                or root.kwargs or root.args[2] != float('-inf')
                or not isinstance(root.args[0], Node)
                or root.args[0].target != aten.zeros_like.default):
            return None, []
        root_value = root.meta.get('val')
        if not tensor(root_value) or root_value.numel() > 1048576:
            return None, []
        shape = tuple(root_value.shape)
        try:
            coordinates = torch.arange(prod(shape), dtype=torch.int32).reshape(shape)
            expected = coordinates.expand(value.meta['val'].shape)

            def reject_tensor(_):
                raise ValueError('broadcast needs static layout operands')

            for view in reversed(views):
                coordinates = view.target(coordinates, *map_arg(view.args[1:], reject_tensor),
                                          **map_arg(view.kwargs, reject_tensor))
            if torch.equal(coordinates, expected):
                return root, views
        except (ValueError, TypeError, RuntimeError):
            pass
        return value, []

    for node in list(graph.nodes):
        op = node.target
        if node.op != 'call_function' or op not in (aten.baddbmm.default, aten.matmul.default):
            continue
        expected = node.meta.get('val')
        if (not tensor(expected) or not expected.is_contiguous()
                or any(user.op == 'output' for user in node.users)):
            continue
        batched_bias = op == aten.baddbmm.default
        if batched_bias:
            if (len(node.args) != 3 or set(node.kwargs) - {'alpha', 'beta'}
                    or any(type(v) not in (int, float) or v != 1 for v in node.kwargs.values())):
                continue
            bias, left, right = node.args
            args = (bias, left, right)
        else:
            if len(node.args) != 2 or node.kwargs:
                continue
            left, right = node.args
            args = (left, right)
        if not all(isinstance(n, Node) and tensor(n.meta.get('val')) for n in args):
            continue
        lhs, rhs = (tuple(n.meta['val'].shape) for n in (left, right))
        old_views = []
        if batched_bias:
            bias, old_views = padding_bias(bias)
            if bias is None:
                continue
            bias_shape = tuple(bias.meta['val'].shape)
            if (len(lhs) != 3 or len(rhs) != 3 or lhs[0] != rhs[0] or lhs[-1] != rhs[-2]
                    or expected.shape != (lhs[0], lhs[1], rhs[-1])
                    or len(bias_shape) > 3 or any(d not in (1, out) for d, out in
                                                  zip(reversed(bias_shape), reversed(expected.shape)))):
                continue
            contraction = (lhs, rhs)
        else:
            # Each left row is independent when the right matrix is shared by
            # all batches, so collapse the batch and row axes without expand.
            if (not 3 <= len(lhs) <= 5 or not 2 <= len(rhs) <= len(lhs)
                    or lhs[:-2] == rhs[:-2] or prod(rhs[:-2]) != 1 or lhs[-1] != rhs[-2]
                    or expected.shape != (*lhs[:-1], rhs[-1])):
                continue
            contraction = ((prod(lhs[:-1]), lhs[-1]), rhs[-2:])
        try:
            program = build_fp32_contraction([spec(shape) for shape in contraction],
                                             working_set_bytes=working_set_bytes)
            if batched_bias:
                build_pointwise('add', [spec(program.shape), spec(bias_shape)])
        except ValueError:
            continue

        inserted = []

        def emit(target, *args, **kwargs):
            value = target(*map_arg(args, lambda n: n.meta['val']), **kwargs)
            result = graph.call_function(target, args, kwargs)
            result.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            result.meta['val'] = value
            inserted.append(result)
            return result

        def dense(value):
            return (value if value.meta['val'].is_contiguous() else
                    emit(aten.clone.default, value, memory_format=torch.contiguous_format))

        with graph.inserting_before(node):
            lhs_value, rhs_value = dense(left), dense(right)
            if batched_bias:
                product = emit(aten.bmm.default, lhs_value, rhs_value)
                result = emit(aten.add.Tensor, product, dense(bias))
            else:
                lhs_value = emit(aten.view.default, lhs_value, list(contraction[0]))
                rhs_value = emit(aten.view.default, rhs_value, list(contraction[1]))
                product = emit(aten.mm.default, lhs_value, rhs_value)
                result = emit(aten.view.default, product, list(expected.shape))
        if result.meta['val'].shape != expected.shape or not result.meta['val'].is_contiguous():
            for item in reversed(inserted):
                graph.erase_node(item)
            continue
        changes.append({'node': node.name, 'operation': str(op), 'shape': list(expected.shape)})
        node.replace_all_uses_with(result)
        graph.erase_node(node)
        for view in old_views:
            if not view.users:
                graph.erase_node(view)
    if changes:
        exported.graph_module.recompile()
    return changes


# Widest FP32 vector-contraction output tcc lowers (measured: 4096 compiles, 4097+ is rejected).
FP32_MAX_COLUMNS = 4096


@lru_cache(maxsize=128)
def _unmasked_attention_tiles(batch, heads, queries, keys, dim, features, working_set_bytes):
    """Find independent batch/head/query tiles with no split softmax or dot product."""
    from .fp32_contraction import aligned_short_axis, build_fp32_contraction
    from .softmax_rules import build_softmax

    def spec(shape):
        return {'shape': shape, 'stride': _strides(shape), 'dtype': 'float32'}

    def admit(batch_size, head_count, query_count):
        prefix = (batch_size, head_count)
        score_shape = (*prefix, query_count, keys)
        for m, k, n in ((query_count, dim, keys), (query_count, keys, features)):
            m, n = map(aligned_short_axis, (m, n))
            build_fp32_contraction([spec((*prefix, m, k)), spec((*prefix, k, n))],
                                   working_set_bytes=working_set_bytes)
        build_softmax([spec(score_shape)], {'dim': -1, 'safe': True})

    if max(prod((batch, heads, seq, width)) for seq, width in
           ((queries, dim), (keys, dim), (keys, features), (queries, features))) * 4 > 64 << 20:
        raise ValueError('attention exceeds the dense layout ABI value limit')

    widths = [batch, heads, queries]
    while True:
        try:
            admit(*widths)
            break
        except ValueError:
            axis = next((i for i, width in enumerate(widths) if width > 1), None)
            if axis is None:
                raise
            width = widths[axis]
            # Prefer regular multiples of eight for the contraction's VE reduction.
            widths[axis] = max(1, width // 2 if axis < 2 or width <= 16 else width // 16 * 8)
    # Preserve ordinary materialization bounds at the joins as well.
    geometry = (batch, heads, queries)
    if prod((size + width - 1) // width for size, width in zip(geometry, widths)) > 4096:
        raise ValueError('attention needs more than 4096 independent tiles')
    ranges = tuple(_tile_ranges(size, width) for size, width in zip(geometry, widths))
    lengths = tuple(sorted({stop - start for start, stop in axis}) for axis in ranges)
    for b in lengths[0]:
        for h in lengths[1]:
            for q in lengths[2]:
                admit(b, h, q)
    for axis, spans in enumerate(ranges):
        if len(spans) <= 1:
            continue
        outer = tuple(max(sizes) for sizes in lengths[:axis])
        suffix = (*geometry[axis + 1:], features)
        def admit_join(widths_at_axis):
            build_concat([spec((*outer, width, *suffix)) for width in widths_at_axis], {'dim': axis})
            return sum(widths_at_axis)

        join_tiles([stop - start for start, stop in spans], admit_join)
    return ranges


def _bf16_attention_fits(batch, heads, queries, keys, dim, features):
    """Unmasked BF16 attention fits whole on the DPE: two BF16 matmuls and a BF16 softmax."""
    import os
    if os.environ.get('FURYNO5_BF16_ATTENTION', '1') == '0':
        return False
    from .batched_matmul import build_batched_matmul
    from .softmax_rules import build_softmax

    def spec(shape):
        return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'bfloat16'}
    prefix = (batch, heads)
    try:
        build_batched_matmul([spec((*prefix, queries, dim)), spec((*prefix, dim, keys))])
        build_batched_matmul([spec((*prefix, queries, keys)), spec((*prefix, keys, features))])
        build_softmax([spec((*prefix, queries, keys))], {'dim': -1})
    except ValueError:
        return False
    return True


def _bf16_attention(graph, node, q, k, v, scale, is_dense, same_indexing):
    """Eager-attention precision: BF16 operands, FP32 DPE accumulation, FP32 softmax math.

    Scores and weights are rounded to BF16 between kernels, as Transformers eager
    attention does; the FP32 lowering keeps them in FP32 on the vector engine.
    """
    import torch
    from torch.fx.node import map_arg
    aten = torch.ops.aten
    inserted = []

    def emit(op, *args, **kwargs):
        result = op(*map_arg(args, lambda n: n.meta['val']), **kwargs)
        emitted = graph.call_function(op, args, kwargs)
        inserted.append(emitted)
        emitted.meta = {key: value for key, value in node.meta.items() if key not in ('val', 'tensor_meta')}
        emitted.meta['val'] = result
        return emitted

    def dense(arg):
        if arg.meta['val'].is_contiguous():
            return arg
        return emit(aten.clone.default, arg, memory_format=torch.contiguous_format)

    with graph.inserting_before(node):
        query = dense(q)
        if scale != 1:
            query = emit(aten.mul.Tensor, query, float(scale))
        key = dense(emit(aten.transpose.int, k, -2, -1))
        scores = emit(aten.matmul.default, query, key)
        weights = emit(aten._softmax.default, scores, -1, False)
        result = emit(aten.matmul.default, weights, dense(v))
        if not is_dense:
            result = emit(aten.transpose.int, result, 1, 2)
            result = emit(aten.clone.default, result, memory_format=torch.contiguous_format)
            result = emit(aten.transpose.int, result, 1, 2)
    if not same_indexing(result.meta['val'].stride()):
        for emitted in reversed(inserted):
            graph.erase_node(emitted)
        return None
    return result


def _bf16_attention_tile_widths(batch, heads, queries, keys, dim, features, max_tiles=4096):
    """Largest (head, query) tile whose BF16 attention fits whole on the DPE; None if none does."""
    h, q = heads, queries
    while not _bf16_attention_fits(batch, h, q, keys, dim, features):
        if h > 1:
            h = (h + 1) // 2
        elif q > 8:
            q = max(8, (q + 1) // 2 // 8 * 8)
        else:
            return None
    if -(-heads // h) * -(-queries // q) > max_tiles:
        return None
    return h, q


def _bf16_attention_tiled(graph, node, q, k, v, scale, is_dense, same_indexing, widths):
    """_bf16_attention per (head, query) tile, joined with the bounded concat rule.

    Each tile is an exact sub-problem (every query row sees all keys), so tiling changes
    no arithmetic; it only bounds the DPE working set for long sequences.
    """
    import torch
    from torch.fx.node import map_arg
    aten = torch.ops.aten
    inserted = []

    def emit(op, *args, **kwargs):
        result = op(*map_arg(args, lambda n: n.meta['val']), **kwargs)
        emitted = graph.call_function(op, args, kwargs)
        inserted.append(emitted)
        emitted.meta = {key: value for key, value in node.meta.items() if key not in ('val', 'tensor_meta')}
        emitted.meta['val'] = result
        return emitted

    def dense(arg):
        if arg.meta['val'].is_contiguous():
            return arg
        return emit(aten.clone.default, arg, memory_format=torch.contiguous_format)

    def part(arg, axis, start, stop, full):
        if start == 0 and stop == full:
            return arg
        return dense(emit(aten.slice.Tensor, arg, axis, start, stop))

    heads, queries = q.meta['val'].shape[1], q.meta['val'].shape[2]
    h_w, q_w = widths
    with graph.inserting_before(node):
        query = dense(q)
        if scale != 1:
            query = emit(aten.mul.Tensor, query, float(scale))
        key = dense(emit(aten.transpose.int, k, -2, -1))
        value = dense(v)
        by_head = []
        for h0, h1 in _tile_ranges(heads, h_w):
            qh, kh, vh = (part(t, 1, h0, h1, heads) for t in (query, key, value))
            rows = []
            for a, b in _tile_ranges(queries, q_w):
                scores = emit(aten.matmul.default, part(qh, 2, a, b, queries), kh)
                weights = emit(aten._softmax.default, scores, -1, False)
                rows.append(emit(aten.matmul.default, weights, vh))
            by_head.append(rows[0] if len(rows) == 1 else join_tiles(rows, lambda chunk: emit(aten.cat.default, chunk, 2)))
        result = by_head[0] if len(by_head) == 1 else join_tiles(by_head, lambda chunk: emit(aten.cat.default, chunk, 1))
        if not is_dense:
            result = emit(aten.transpose.int, result, 1, 2)
            result = emit(aten.clone.default, result, memory_format=torch.contiguous_format)
            result = emit(aten.transpose.int, result, 1, 2)
    if not same_indexing(result.meta['val'].stride()):
        for emitted in reversed(inserted):
            graph.erase_node(emitted)
        return None
    return result


def lower_static_sdpa(exported, binding, *, working_set_bytes=128 << 20):
    """Lower static attention with a proved predicate or explicit FP32 additive bias."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx import Node
    from torch.fx.node import map_arg

    from .static_values import collect_static_values
    from .attention_mask import is_causal_keep_mask, prove_padding_conditions
    from .fp32_contraction import aligned_short_axis

    aten = torch.ops.aten
    graph = exported.graph
    candidates = [n for n in graph.nodes if n.op == 'call_function'
                  and n.target == aten.scaled_dot_product_attention.default]
    if not candidates:
        return []
    values, proofs = collect_static_values(exported, binding, with_provenance=True)
    masks = {n.args[3] if len(n.args) > 3 else n.kwargs.get('attn_mask') for n in candidates}
    padding, _ = prove_padding_conditions(
        mask for mask in masks if isinstance(mask, Node) and mask.name not in values)
    lowered = []
    biases = {}
    for node in candidates:
        if not 3 <= len(node.args) <= 6 or set(node.kwargs) - {
            'attn_mask', 'dropout_p', 'is_causal', 'scale', 'enable_gqa'
        } or any(user.op == 'output' for user in node.users):
            continue
        options = dict(zip(('attn_mask', 'dropout_p', 'is_causal'), node.args[3:]))
        if options.keys() & node.kwargs.keys():
            continue
        options.update(node.kwargs)
        if (type(options.get('dropout_p', 0.0)) not in (float, int)
                or options.get('dropout_p', 0.0) != 0
                or options.get('is_causal', False) is not False
                or options.get('enable_gqa', False) is not False):
            continue
        mask = options.get('attn_mask')
        if mask is not None and not isinstance(mask, Node):
            continue
        proof = proofs.get(mask.name, {}) if mask is not None else {}
        if mask is not None and not proof.get('buffer_dependencies', [None]) and (
                proof.get('literal_bool') is True
                or mask.name in values and values[mask.name].dtype == torch.bool and values[mask.name].all().item()):
            mask = None  # A static all-true keep mask (Transformers 5 encoders) is unmasked attention.
        mask_value = mask.meta.get('val') if mask is not None else None
        additive = (isinstance(mask_value, FakeTensor) and mask_value.layout == torch.strided
                    and mask_value.device.type == 'cpu' and mask_value.dtype == torch.float32
                    and not mask_value.requires_grad and 1 <= mask_value.ndim <= 4
                    and all(type(s) is int and s > 0 for s in mask_value.shape))
        dynamic = mask in padding and not padding[mask]['attributes'].get('rank2')
        if (mask is not None and not (dynamic or additive)
                and (mask.name not in values or values[mask.name].dtype != torch.bool
                     or proofs[mask.name]['buffer_dependencies'])):
            continue
        q, k, v = node.args[:3]
        if not all(isinstance(n, Node) for n in (q, k, v)):
            continue
        expected = node.meta.get('val')
        meta = [n.meta.get('val') for n in (q, k, v)]
        if not all(isinstance(t, FakeTensor) and t.layout == torch.strided
                   and t.device.type == 'cpu' and t.dtype in (torch.bfloat16, torch.float32)
                   and not t.requires_grad and t.ndim == 4
                   and all(type(s) is int and s > 0 for s in t.shape)
                   for t in (*meta, expected)):
            continue
        mq, mk, mv = meta
        batch, heads, queries, dim = mq.shape
        keys, features = mk.shape[2], mv.shape[3]
        if (mq.dtype != mk.dtype or mq.dtype != mv.dtype or mq.dtype != expected.dtype
                or mk.shape != (batch, heads, keys, dim) or mv.shape[:3] != (batch, heads, keys)
                or expected.shape != (batch, heads, queries, features)):
            continue
        # Tiles split batch/heads/queries only, so a proved padding/causal bias slices like an additive one.
        can_tile = mask is None or additive or dynamic
        attention_budget = min(working_set_bytes, 120 << 20) if can_tile else 120 << 20
        oversized = 12 * prod((batch, heads, queries, keys, max(dim, features))) > attention_budget
        if oversized and not can_tile:
            continue
        causal = False
        if additive:
            if mq.dtype != torch.float32 or any(
                    dim not in (1, expected_dim) for dim, expected_dim in
                    zip(reversed(mask_value.shape), (keys, queries, heads, batch))):
                continue
        elif dynamic:
            mask_shape = tuple(mask.meta['val'].shape)
            if (mask_shape[0] != batch or mask_shape[-2] not in (1, queries)
                    or mask_shape[-1] != keys or torch.get_default_dtype() != torch.float32):
                continue
            causal = padding[mask]['attributes'].get('causal', False)
        elif mask is not None and not values[mask.name].all().item():
            causal = is_causal_keep_mask(values[mask.name], queries, keys)
            if not causal or torch.get_default_dtype() != torch.float32:
                continue
        merged_heads_stride = (heads * queries * features, features, heads * features, 1)
        is_dense = expected.is_contiguous()
        # Interior singleton axes do not affect the attention result's addressing.
        def same_indexing(strides):
            return all(size == 1 or actual == wanted
                       for size, actual, wanted in zip(expected.shape, strides, expected.stride()))

        if not is_dense and not same_indexing(merged_heads_stride):
            continue
        scale = options.get('scale')
        if scale is None:
            scale = 1 / sqrt(dim)
        if type(scale) not in (float, int) or not isfinite(scale) or scale <= 0:
            continue
        if mask is None and mq.dtype == torch.bfloat16 and _bf16_attention_fits(
                batch, heads, queries, keys, dim, features):
            result = _bf16_attention(graph, node, q, k, v, scale, is_dense, same_indexing)
            if result is None:
                continue
            lowered.append({'node': node.name, 'shape': list(expected.shape), 'mask': False,
                            'causal': False, 'bf16_dpe': True})
            node.replace_all_uses_with(result)
            graph.erase_node(node)
            continue
        # Long BF16 attention: exact (head, query) tiles that each fit whole on the DPE.
        widths = (_bf16_attention_tile_widths(batch, heads, queries, keys, dim, features)
                  if mask is None and mq.dtype == torch.bfloat16 and os.environ.get('FURYNO5_BF16_ATTENTION', '1') != '0'
                  else None)
        if widths is not None:
            result = _bf16_attention_tiled(graph, node, q, k, v, scale, is_dense, same_indexing, widths)
            if result is not None:
                lowered.append({'node': node.name, 'shape': list(expected.shape), 'mask': False,
                                'causal': False, 'bf16_dpe': True, 'bf16_tiles': list(widths)})
                node.replace_all_uses_with(result)
                graph.erase_node(node)
                continue
        scale = sqrt(scale)
        tiles = None
        if oversized:
            try:
                tiles = _unmasked_attention_tiles(batch, heads, queries, keys, dim, features,
                                                  working_set_bytes)
            except ValueError:
                continue
        tiled = tiles is not None

        inserted = []

        def emit(op, *args, **kwargs):
            val = lambda n: n.meta['val']
            result = op(*map_arg(args, val), **kwargs)
            emitted = graph.call_function(op, args, kwargs)
            inserted.append(emitted)
            emitted.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            emitted.meta['val'] = result
            return emitted

        def fp32(arg):
            if arg.meta['val'].dtype == torch.float32:
                return arg
            return emit(aten._to_copy.default, arg, dtype=torch.float32)

        def matmul(left, right):
            if not (dynamic or additive or tiled):
                return emit(aten.matmul.default, left, right)
            m, k = left.meta['val'].shape[-2:]
            n = right.meta['val'].shape[-1]
            if n > FP32_MAX_COLUMNS:
                # tcc rejects FP32 vector contractions wider than 4096 output columns; columns are
                # independent, so compute balanced 128-aligned panels and join them on the last axis.
                panels = -(-n // FP32_MAX_COLUMNS)
                width = -(-n // panels // 128) * 128
                edges = list(range(0, n, width)) + [n]
                return emit(aten.cat.default, [matmul(left, dense(emit(aten.slice.Tensor, right, -1, a, b)))
                                               for a, b in zip(edges, edges[1:])], -1)
            # Short irregular FP32 tiles can fail the SDK's fused reduction.
            dm, dk, dn = (aligned_short_axis(size) - size for size in (m, k, n))
            if tiled:
                dk = 0  # Keep the entire original K domain for every tile.
            if not (dm or dk or dn):
                return emit(aten.matmul.default, left, right)
            if dk or dm:
                left = emit(aten.constant_pad_nd.default, left, [0, dk, 0, dm], 0.)
            if dn or dk:
                right = emit(aten.constant_pad_nd.default, right, [0, dn, 0, dk], 0.)
            result = emit(aten.matmul.default, left, right)
            if dm:
                result = emit(aten.slice.Tensor, result, -2, 0, m)
            if dn:
                result = emit(aten.slice.Tensor, result, -1, 0, n)
            if (dm or dn) and not result.meta['val'].is_contiguous():
                result = dense(result)
            return result

        def dense(arg):
            if arg.meta['val'].is_contiguous():
                return arg
            return emit(aten.clone.default, arg, memory_format=torch.contiguous_format)

        def slice_dense(arg, axis, span):
            start, stop = span
            if start == 0 and stop == arg.meta['val'].shape[axis]:
                return arg
            return dense(emit(aten.slice.Tensor, arg, axis, start, stop))

        def join(parts, axis):
            return join_tiles(parts, lambda chunk: emit(aten.cat.default, chunk, axis))

        def mask_tile(batch_span, head_span, query_span, source=None):
            tile = mask if source is None else source
            shape = tile.meta['val'].shape
            offset = 4 - len(shape)
            for axis, span in enumerate((batch_span, head_span, query_span)):
                dim = axis - offset
                if dim >= 0 and shape[dim] != 1:
                    tile = slice_dense(tile, dim, span)
            return dense(tile)

        def tiled_attention(left, right, value):
            batches = []
            for batch_span in tiles[0]:
                batch_left, batch_right, batch_value = (
                    slice_dense(arg, 0, batch_span) for arg in (left, right, value))
                heads_result = []
                for head_span in tiles[1]:
                    query, key, val = (
                        slice_dense(arg, 1, head_span) for arg in (batch_left, batch_right, batch_value))
                    query_result = []
                    for query_span in tiles[2]:
                        scores = matmul(slice_dense(query, 2, query_span), key)
                        if additive:
                            scores = emit(aten.add.Tensor, scores,
                                          mask_tile(batch_span, head_span, query_span))
                        elif dynamic:
                            scores = emit(aten.add.Tensor, scores,
                                          mask_tile(batch_span, head_span, query_span, bias))
                        weights = emit(aten._safe_softmax.default, scores, -1)
                        query_result.append(matmul(weights, val))
                    heads_result.append(join(query_result, 2))
                batches.append(join(heads_result, 1))
            return join(batches, 0)

        with graph.inserting_before(node):
            def scaled(arg):
                arg = fp32(arg)
                if not tiled:
                    return emit(aten.mul.Tensor, arg, scale)
                shape = tuple(arg.meta['val'].shape)
                flat = emit(aten.view.default, dense(arg), [prod(shape)])
                return emit(aten.view.default, emit(aten.mul.Tensor, flat, scale), list(shape))

            left = scaled(q)
            right = scaled(k)
            right = emit(aten.transpose.int, right, -2, -1)
            if tiled:
                if dynamic:
                    bias = biases.get(mask)
                    if bias is None:
                        bias = emit(aten.where.Scalar, mask, 0.0, float('-inf'))
                result = tiled_attention(dense(left), dense(right), dense(fp32(v)))
            else:
                scores = matmul(left, right)
                if additive:
                    scores = emit(aten.add.Tensor, scores, mask)
                elif causal or dynamic:
                    bias = biases.get(mask)
                    if bias is None:
                        bias = emit(aten.where.Scalar, mask, 0.0, float('-inf'))
                    scores = emit(aten.add.Tensor, scores, bias)
                weights = emit(aten._safe_softmax.default, scores, -1)
                result = matmul(weights, fp32(v))
            if expected.dtype != torch.float32:
                result = emit(aten._to_copy.default, result, dtype=expected.dtype)
            if not is_dense:
                result = emit(aten.transpose.int, result, 1, 2)
                result = emit(aten.clone.default, result, memory_format=torch.contiguous_format)
                result = emit(aten.transpose.int, result, 1, 2)
            elif not same_indexing(result.meta['val'].stride()):
                result = emit(aten.clone.default, result, memory_format=torch.contiguous_format)
        if not same_indexing(result.meta['val'].stride()):
            for emitted in reversed(inserted):
                graph.erase_node(emitted)
            continue
        lowered.append({'node': node.name, 'shape': list(expected.shape), 'mask': mask is not None,
                        'causal': causal})
        if tiled:
            lowered[-1]['tile_counts'] = dict(zip(('batch', 'heads', 'queries'), map(len, tiles)))
        if dynamic:
            lowered[-1]['dynamic_padding'] = True
            if 'window_radius' in padding[mask]['attributes']:
                lowered[-1]['window_radius'] = padding[mask]['attributes']['window_radius']
        elif additive:
            lowered[-1]['additive_bias'] = True
        if causal or dynamic:
            biases[mask] = bias
        node.replace_all_uses_with(result)
        graph.erase_node(node)
    if lowered:
        # Remove only now-unused compile-time mask values.
        for node in reversed(list(graph.nodes)):
            if node.op == 'call_function' and not node.users and (node.name in values or node.name in proofs):
                graph.erase_node(node)
        graph.lint()
        exported.graph_module.recompile()
    return lowered
