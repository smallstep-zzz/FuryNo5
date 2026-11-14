"""Lower fixed inference attention through the existing FP32 operator families."""

from math import isfinite, prod, sqrt


_ATTENTION_WORKING_BYTES = 120 << 20


def _query_tiles(batch, heads, queries, keys, dim, features):
    """Choose a bounded query partition that the existing FP32 rules can lower."""
    from .concat_rules import build_concat
    from .fp32_contraction import build_fp32_contraction
    from .softmax_rules import build_softmax
    from .tcl_layout import _strides

    prefix = (batch, heads)
    row_bytes = 12 * prod((*prefix, keys, max(dim, features)))
    transposed_key = (*prefix, dim, keys)
    value = (*prefix, keys, features)
    if any(4 * prod(shape) > 64 << 20 for shape in ((*prefix, queries, dim), transposed_key, value)):
        return ()

    def spec(shape):
        return {'shape': shape, 'stride': _strides(shape), 'dtype': 'float32'}

    # Keep the graph bounded and apply the same admission to the final partial tile.
    for width in (32, 16, 8, 4, 2, 1):
        if width >= queries or width * row_bytes > _ATTENTION_WORKING_BYTES:
            continue
        count, remainder = divmod(queries, width)
        if count + bool(remainder) > 32:
            break
        sizes = (width,) * count + ((remainder,) if remainder else ())
        try:
            for size in dict.fromkeys(sizes):
                query = (*prefix, size, dim)
                scores = (*prefix, size, keys)
                build_fp32_contraction((spec(query), spec(transposed_key)))
                build_softmax((spec(scores),), {'dim': -1, 'safe': True})
                build_fp32_contraction((spec(scores), spec(value)))
            build_concat([spec((*prefix, size, features)) for size in sizes], {'dim': -2})
        except ValueError:
            continue
        return sizes
    return ()


def lower_static_sdpa(exported, binding):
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
        tiles = ()
        if 12 * prod((batch, heads, queries, keys, max(dim, features))) > _ATTENTION_WORKING_BYTES:
            if mask is not None or mq.dtype != torch.float32:
                continue
            tiles = _query_tiles(batch, heads, queries, keys, dim, features)
            if not tiles:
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
        scale = sqrt(scale)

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

        def dense(arg):
            if arg.meta['val'].is_contiguous():
                return arg
            return emit(aten.clone.default, arg, memory_format=torch.contiguous_format)

        def scaled(arg):
            if not tiles:
                return emit(aten.mul.Tensor, fp32(arg), scale)
            shape = tuple(arg.meta['val'].shape)
            flat = emit(aten.view.default, dense(arg), [prod(shape)])
            flat = emit(aten.mul.Tensor, flat, scale)
            return emit(aten.view.default, flat, list(shape))

        def matmul(left, right):
            if not (dynamic or additive):
                return emit(aten.matmul.default, left, right)
            m, k = left.meta['val'].shape[-2:]
            n = right.meta['val'].shape[-1]
            # Short irregular FP32 tiles can fail the SDK's fused reduction.
            dm, dk, dn = (aligned_short_axis(size) - size for size in (m, k, n))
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
            return result

        def attention(left, right, value):
            scores = matmul(left, right)
            if additive:
                scores = emit(aten.add.Tensor, scores, mask)
            elif causal or dynamic:
                scores = emit(aten.add.Tensor, scores, bias)
            weights = emit(aten._safe_softmax.default, scores, -1)
            return matmul(weights, value)

        with graph.inserting_before(node):
            left = scaled(q)
            right = scaled(k)
            right = emit(aten.transpose.int, right, -2, -1)
            if causal or dynamic:
                bias = biases.get(mask)
                if bias is None:
                    bias = emit(aten.where.Scalar, mask, 0.0, float('-inf'))
            if tiles:
                # Only queries are independent. Every softmax still sees all K/V rows.
                right, value = dense(right), dense(v)
                parts = []
                start = 0
                for size in tiles:
                    query = dense(emit(aten.slice.Tensor, left, -2, start, start + size))
                    parts.append(attention(query, right, value))
                    start += size
                result = emit(aten.cat.default, parts, -2)
            else:
                result = attention(left, right, fp32(v))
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
        if tiles:
            lowered[-1]['query_tiles'] = list(tiles)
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
            if node.op == 'call_function' and not node.users and node.name in values:
                graph.erase_node(node)
        graph.lint()
        exported.graph_module.recompile()
    return lowered
