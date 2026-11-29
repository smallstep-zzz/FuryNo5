"""Keep chosen high-level ATen ops intact for the official SDK routes.

`inference_decompositions(preserve_ops=...)` drops the listed overloads from the
decomposition table so the SDK receives the original operation instead of its
pieces. The default preserves nothing: the SDK importer refused
`native_layer_norm` and biased BF16 `addmm` before (docs/SEMANTIC_OPS.md), so
each preserved op needs its own NPU evidence before it becomes a default.
"""

# name -> why the RNGD route benefits from receiving the op whole.
CANDIDATES = {
    'aten.scaled_dot_product_attention.default': 'one attention unit instead of bmm/exp/sum/div pieces',
    'aten.linear.default': 'Contraction Engine with bias, instead of transpose + mm + add',
    'aten.addmm.default': 'contraction with fused bias (biased BF16 import gap recorded)',
    'aten.layer_norm.default': 'one normalization instead of mean/var/rsqrt pieces',
    'aten.native_layer_norm.default': 'core form of layer_norm (SDK importer refused it before)',
    'aten.rms_norm.default': 'one RMS normalization; see recover_rms_norm for model-written forms',
    'aten.gelu.default': 'one activation instead of erf polynomial pieces',
    'aten._softmax.default': 'one softmax instead of max/sub/exp/sum/div',
    'aten.silu.default': 'one activation instead of sigmoid * x',
    'aten.group_norm.default': 'one normalization instead of reshape/mean/var pieces',
    'aten.upsample_bilinear2d.vec': 'one resize instead of index/gather arithmetic',
    'aten.upsample_nearest2d.vec': 'one resize instead of index arithmetic',
}


def resolve(names):
    """Validate preserve names and return the matching OpOverloads (stable order)."""
    import torch
    names = tuple(dict.fromkeys(names or ()))
    unknown = [name for name in names if name not in CANDIDATES]
    if unknown:
        raise ValueError('Unknown preserve op(s): ' + ', '.join(unknown) + '; choose from ' + ', '.join(sorted(CANDIDATES)))
    ops = []
    for name in names:
        _, op, overload = name.split('.')
        ops.append(getattr(getattr(torch.ops.aten, op), overload))
    return ops


def recover_rms_norm(exported):
    """Replace a model-written FP32 RMS normalization with `aten.rms_norm`.

    Matches `h * rsqrt(mean(h ** 2, -1, keepdim=True) + eps)` on one FP32 tensor
    `h` (the Llama/Qwen/Gemma RMSNorm core). aten.rms_norm computes exactly these
    FP32 operations in this order, so the result is bitwise equal. Casts and the
    weight multiply around the core are left as written, since moving the weight
    into rms_norm would change where rounding happens.
    """
    import torch
    aten = torch.ops.aten
    graph, changed = exported.graph, []

    def only_user(node):
        return next(iter(node.users)) if len(node.users) == 1 else None

    for pow_node in list(graph.nodes):
        if pow_node.op != 'call_function' or pow_node.target != aten.pow.Tensor_Scalar or pow_node.args[1:] != (2,):
            continue
        h = pow_node.args[0]
        value = getattr(h, 'meta', {}).get('val')
        mean = only_user(pow_node)
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.ndim < 1
                or mean is None or mean.target != aten.mean.dim or mean.kwargs
                or mean.args[1:] not in (([-1], True), ([value.ndim - 1], True))):
            continue
        add = only_user(mean)
        if add is None or add.target not in (aten.add.Tensor, aten.add.Scalar) or add.kwargs or add.args[0] is not mean:
            continue
        eps = add.args[1]
        if type(eps) not in (int, float) or not 0 < eps < 1:
            continue
        rsqrt = only_user(add)
        if rsqrt is None or rsqrt.target != aten.rsqrt.default:
            continue
        mul = only_user(rsqrt)
        if mul is None or mul.target != aten.mul.Tensor or mul.kwargs or set(mul.args) != {h, rsqrt}:
            continue
        with graph.inserting_before(mul):
            norm = graph.call_function(aten.rms_norm.default, (h, [value.shape[-1]], None, float(eps)))
        norm.meta = dict(mul.meta)
        mul.replace_all_uses_with(norm)
        for node in (mul, rsqrt, add, mean, pow_node):
            graph.erase_node(node)
        changed.append({'node': norm.name, 'width': int(value.shape[-1]), 'eps': float(eps)})
    if changed:
        graph.lint()
        exported.graph_module.recompile()
    return changed


def apply(exported, preserve_ops, rewrites=()):
    """Run the semantic recoveries the preserve list makes useful; return a receipt."""
    receipt = {'preserved_ops': list(dict.fromkeys(preserve_ops or ()))}
    if 'aten.rms_norm.default' in receipt['preserved_ops']:
        receipt['rms_norm_recovered'] = len(recover_rms_norm(exported))
    if rewrites:
        from .semantic_rewrites import run
        receipt['rewrites'] = run(exported, tuple(dict.fromkeys(rewrites)))
    return receipt
