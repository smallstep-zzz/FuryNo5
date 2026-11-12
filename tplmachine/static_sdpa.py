"""Lower fixed inference attention through the existing FP32 operator families."""

from math import isfinite, prod, sqrt


def lower_static_sdpa(exported, binding):
    """Lower unmasked or statically proven all-true/causal attention."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx import Node
    from torch.fx.node import map_arg

    from .static_values import collect_static_values
    from .attention_mask import is_causal_keep_mask

    aten = torch.ops.aten
    graph = exported.graph
    candidates = [n for n in graph.nodes if n.op == 'call_function'
                  and n.target == aten.scaled_dot_product_attention.default]
    if not candidates:
        return []
    values, proofs = collect_static_values(exported, binding, with_provenance=True)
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
        if mask is not None:
            if (not isinstance(mask, Node) or mask.name not in values
                    or values[mask.name].dtype != torch.bool
                    or proofs[mask.name]['buffer_dependencies']):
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
                or expected.shape != (batch, heads, queries, features)
                or 12 * prod((batch, heads, queries, keys, max(dim, features))) > 120 << 20):
            continue
        causal = False
        if mask is not None and not values[mask.name].all().item():
            causal = is_causal_keep_mask(values[mask.name], queries, keys)
            if not causal or torch.get_default_dtype() != torch.float32:
                continue
        merged_heads_stride = (heads * queries * features, features, heads * features, 1)
        is_dense = expected.is_contiguous()
        if not is_dense and tuple(expected.stride()) != merged_heads_stride:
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

        with graph.inserting_before(node):
            left = emit(aten.mul.Tensor, fp32(q), scale)
            right = emit(aten.mul.Tensor, fp32(k), scale)
            right = emit(aten.transpose.int, right, -2, -1)
            scores = emit(aten.matmul.default, left, right)
            if causal:
                bias = biases.get(mask)
                if bias is None:
                    bias = emit(aten.where.Scalar, mask, 0.0, float('-inf'))
                scores = emit(aten.add.Tensor, scores, bias)
            weights = emit(aten._safe_softmax.default, scores, -1)
            result = emit(aten.matmul.default, weights, fp32(v))
            if expected.dtype != torch.float32:
                result = emit(aten._to_copy.default, result, dtype=expected.dtype)
            if not is_dense:
                result = emit(aten.transpose.int, result, 1, 2)
                result = emit(aten.clone.default, result, memory_format=torch.contiguous_format)
                result = emit(aten.transpose.int, result, 1, 2)
            elif result.meta['val'].stride() != expected.stride():
                result = emit(aten.clone.default, result, memory_format=torch.contiguous_format)
        if result.meta['val'].stride() != expected.stride():
            for emitted in reversed(inserted):
                graph.erase_node(emitted)
            continue
        lowered.append({'node': node.name, 'shape': list(expected.shape), 'mask': mask is not None,
                        'causal': causal})
        if causal:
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
