"""Route qualified ATen ops to Furiosa's own TCL kernels (furiosa-kernels).

Each family maps one original operation (or one model-written block) to an
existing official ``@tcl.kernel``; FuryNo5 writes no TCL for it. Matched nodes
become one ``TclModule`` call, following the coarse-route substitution, and the
module is exported again for the official SDK compile.

Official kernels are BF16 and compute differently from PyTorch in places
(LayerNorm uses E[x^2]-E[x]^2, MLP rounds between projections). Results are not
bitwise equal: every routed family needs an NPU numerical gate before use.
"""
import operator

# family -> (module, kernel attribute). Imported only when a real kernel is built.
KERNELS = {
    'sdpa': ('furiosa.tcl.examples.attention', 'attention_kernel'),
    'swiglu_mlp': ('furiosa.kernels.common.naive.dense_mlp_bf16', 'dense_mlp_bf16_naive'),
    'layer_norm_2d': ('furiosa.kernels.common.layer_norm', 'layer_norm_2d_bf16_last_naive'),
    'layer_norm_3d': ('furiosa.kernels.common.layer_norm', 'layer_norm_3d_bf16_last_naive'),
}
FAMILIES = ('sdpa', 'swiglu_mlp', 'layer_norm')


def official_kernel(family, constexpr, bindings):
    """Specialize the official kernel to the node's axis sizes (strict shape checking).

    Needs only ``furiosa-kernels`` (pure Python); some kernels use axis sizes as
    numbers, so a symbolic build is not enough.
    """
    import importlib
    from furiosa.tcl import specialize_kernel
    module, name = KERNELS[family]
    kernel = getattr(importlib.import_module(module), name)
    return specialize_kernel(kernel, dict(bindings), constexpr=constexpr or None)


def official_factory(family, constexpr, bindings):
    """Build the real TclModule; needs the installed SDK (furiosa-torch, furiosa-kernels)."""
    from furiosa.torch import TclModule
    return TclModule(official_kernel(family, constexpr, bindings))


def _val(node):
    return getattr(node, 'meta', {}).get('val')


def _bf16(*nodes):
    import torch
    values = [_val(n) for n in nodes]
    return all(isinstance(v, torch.Tensor) and v.dtype == torch.bfloat16 for v in values)


def _args(node, names, defaults):
    """Positional + keyword arguments of one call, or None when unexpected keys appear."""
    if len(node.args) > len(names) or set(node.kwargs) - set(names):
        return None
    values = dict(defaults) | dict(zip(names, node.args)) | dict(node.kwargs)
    return [values.get(name) for name in names]


def match_sdpa(node):
    """Return (q, k, v, mask, scale, causal) for a routable SDPA call, else a reason string."""
    import math
    import torch
    if node.target != torch.ops.aten.scaled_dot_product_attention.default:
        return 'not sdpa'
    parsed = _args(node, ('query', 'key', 'value', 'attn_mask', 'dropout_p', 'is_causal', 'scale', 'enable_gqa'),
                   {'attn_mask': None, 'dropout_p': 0.0, 'is_causal': False, 'scale': None, 'enable_gqa': False})
    if parsed is None:
        return 'unknown sdpa arguments'
    q, k, v, mask, dropout, causal, scale, gqa = parsed
    if dropout != 0.0 or gqa:
        return 'dropout and enable_gqa are not routed'
    if causal and mask is not None:
        return 'is_causal with an explicit mask is not routed'
    if not _bf16(q, k, v):
        return 'official attention kernel is BF16'
    qv, kv, vv = _val(q), _val(k), _val(v)
    if (qv.ndim != 4 or kv.shape != vv.shape or kv.ndim != 4 or qv.shape[:2] != kv.shape[:2]
            or qv.shape[3] != kv.shape[3]):
        return 'needs [B,H,S,D] query/key/value with equal heads and head size'
    if causal and qv.shape[2] != kv.shape[2]:
        return 'is_causal needs equal query and key lengths'
    if mask is not None:
        mv = _val(mask)
        b, _, sq, sk = (*qv.shape[:2], qv.shape[2], kv.shape[2])
        if (not isinstance(mv, torch.Tensor) or mv.dtype != torch.bool or mv.ndim != 4
                or tuple(mv.shape) not in ((b, 1, sq, sk), (1, 1, sq, sk))):
            return 'mask must be boolean [B or 1, 1, Sq, Sk] (one mask for all heads)'
    scale = 1.0 / math.sqrt(qv.shape[3]) if scale is None else float(scale)
    return q, k, v, mask, scale, bool(causal)


def match_swiglu_mlp(down):
    """Return (x, gate_w, up_w, down_w, nodes) for down(silu(gate(x)) * up(x)) without bias."""
    import torch
    aten = torch.ops.aten

    def linear(node):
        if node.op != 'call_function' or node.target != aten.linear.default:
            return None
        parsed = _args(node, ('input', 'weight', 'bias'), {'bias': None})
        return None if parsed is None or parsed[2] is not None else parsed[:2]

    tail = linear(down)
    if tail is None:
        return 'not a bias-free linear'
    product = tail[0]
    if product.op != 'call_function' or product.target != aten.mul.Tensor or product.kwargs or len(product.users) != 1:
        return 'down projection does not consume a gate product'
    for activated, up in (product.args, product.args[::-1]):
        if (getattr(activated, 'target', None) == aten.silu.default and len(activated.users) == 1
                and len(activated.args) == 1 and not activated.kwargs and linear(up) and len(up.users) == 1):
            gate = activated.args[0]
            gate_parts, up_parts = linear(gate), linear(up)
            if gate_parts and len(gate.users) == 1 and gate_parts[0] is up_parts[0]:
                x = gate_parts[0]
                if not _bf16(x, gate_parts[1], up_parts[1], tail[1]) or _val(x).ndim not in (2, 3):
                    return 'official MLP kernel is BF16 with [T,D] or [B,S,D] input'
                return x, gate_parts[1], up_parts[1], tail[1], (gate, activated, up, product, down)
    return 'not a SwiGLU block'


def match_layer_norm(node):
    """Return (x, weight, bias, eps, family) for a last-axis BF16 LayerNorm with affine terms."""
    import torch
    if node.target != torch.ops.aten.layer_norm.default:
        return 'not layer_norm'
    parsed = _args(node, ('input', 'normalized_shape', 'weight', 'bias', 'eps', 'cudnn_enable'),
                   {'weight': None, 'bias': None, 'eps': 1e-5, 'cudnn_enable': True})
    if parsed is None:
        return 'unknown layer_norm arguments'
    x, shape, weight, bias, eps, _ = parsed
    value = _val(x)
    if weight is None or bias is None or not _bf16(x, weight, bias):
        return 'official LayerNorm kernel is BF16 with weight and bias'
    if not isinstance(value, torch.Tensor) or list(shape) != [value.shape[-1]] or value.ndim not in (2, 3):
        return 'needs normalization over the last axis of a 2D or 3D input'
    return x, weight, bias, float(eps), f'layer_norm_{value.ndim}d'


def route_official_kernels(model, example_inputs, families=FAMILIES, *, factory=None):
    """Return (GraphModule, receipt) with qualified nodes replaced by official TCL kernels.

    ``factory(family, constexpr, bindings)`` must return a module taking the kernel's tensor
    arguments and returning a tuple; the default builds the real SDK TclModule.
    """
    import torch
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise ValueError('Unknown official kernel family: ' + ', '.join(sorted(unknown)))
    factory = factory or official_factory
    with torch.no_grad():
        module = torch.export.export(model.eval() if hasattr(model, 'eval') else model,
                                     tuple(example_inputs), strict=False).module()
    graph, receipt, count = module.graph, {'routed': {}, 'skipped': {}}, 0

    def install(family, constexpr, bindings):
        nonlocal count
        name = f'_fury_official_{family}_{count}'
        count += 1
        module.add_module(name, factory(family, constexpr, bindings))
        receipt.setdefault('kernels', []).append({'family': family, 'bindings': dict(bindings),
                                                  'constexpr': dict(constexpr or {})})
        return name

    def call(before, name, args, like=None):
        with graph.inserting_before(before):
            packed = graph.call_module(name, tuple(args))
            result = graph.call_function(operator.getitem, (packed, 0))
        # Later matches read shape/dtype from inputs; the kernel output keeps the original contract.
        if like is not None:
            result.meta = dict(like.meta)
        return result

    def note(reason):
        receipt['skipped'][reason] = receipt['skipped'].get(reason, 0) + 1

    for node in list(graph.nodes):
        if node.op != 'call_function':
            continue
        if 'sdpa' in families and node.target == torch.ops.aten.scaled_dot_product_attention.default:
            found = match_sdpa(node)
            if isinstance(found, str):
                note(found); continue
            q, k, v, mask, scale, causal = found
            b, _, sq, _ = _val(q).shape
            sk = _val(k).shape[2]
            with graph.inserting_before(node):
                if mask is None:
                    # True means attend; is_causal is PyTorch's top-left aligned lower triangle.
                    allowed = torch.ones(sq, sk, dtype=torch.bool)
                    allowed = (allowed.tril() if causal else allowed).expand(b, sq, sk).contiguous()
                    buffer = f'_fury_official_mask_{count}'
                    module.register_buffer(buffer, allowed)  # persistent: a non-persistent buffer exports as an unbindable constant
                    kernel_mask = graph.get_attr(buffer)
                else:
                    kernel_mask = graph.call_function(torch.ops.aten.select.int, (mask, 1, 0))
                    if _val(mask).shape[0] != b:
                        kernel_mask = graph.call_function(torch.ops.aten.expand.default, (kernel_mask, [b, sq, sk]))
            result = call(node, install('sdpa', {'scale': scale}, dict(B=b, H=_val(q).shape[1], Sq=sq, Sk=sk, D=_val(q).shape[3])),
                          (q, k, v, kernel_mask), like=node)
            node.replace_all_uses_with(result)
            graph.erase_node(node)
            receipt['routed']['sdpa'] = receipt['routed'].get('sdpa', 0) + 1
        elif 'swiglu_mlp' in families and node.target == torch.ops.aten.linear.default:
            found = match_swiglu_mlp(node)
            if isinstance(found, str):
                continue  # most linears are not an MLP tail; not a skip worth reporting
            x, gate_w, up_w, down_w, nodes = found
            shape = list(_val(x).shape)
            with graph.inserting_before(node):
                tokens = graph.call_function(torch.ops.aten.reshape.default, (x, [-1, shape[-1]])) if len(shape) == 3 else x
            tokens_count = shape[0] * shape[1] if len(shape) == 3 else shape[0]
            result = call(node, install('swiglu_mlp', None, dict(T=tokens_count, D=shape[-1], F=_val(gate_w).shape[0])),
                          (tokens, gate_w, up_w, down_w), like=None if len(shape) == 3 else node)
            if len(shape) == 3:
                with graph.inserting_before(node):
                    result = graph.call_function(torch.ops.aten.reshape.default, (result, shape[:-1] + [_val(down_w).shape[0]]))
                result.meta = dict(node.meta)
            node.replace_all_uses_with(result)
            for dead in reversed(nodes):
                graph.erase_node(dead)
            receipt['routed']['swiglu_mlp'] = receipt['routed'].get('swiglu_mlp', 0) + 1
        elif 'layer_norm' in families and node.target == torch.ops.aten.layer_norm.default:
            found = match_layer_norm(node)
            if isinstance(found, str):
                note(found); continue
            x, weight, bias, eps, family = found
            sizes = list(_val(x).shape)
            axes = dict(zip(('E0', 'E1')[:len(sizes) - 1], sizes[:-1])) | {'N0': sizes[-1]}
            result = call(node, install(family, {'eps': eps}, axes), (x, weight, bias), like=node)
            node.replace_all_uses_with(result)
            graph.erase_node(node)
            receipt['routed']['layer_norm'] = receipt['routed'].get('layer_norm', 0) + 1
    graph.eliminate_dead_code()
    graph.lint()
    module.recompile()
    return module, receipt
