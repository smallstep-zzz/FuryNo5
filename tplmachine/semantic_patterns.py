"""Built-in semantic patterns. Importing this module registers them in REGISTRY.

Each matcher starts from one anchor node and returns a ``Match`` or ``None``.
Matchers only read the graph. They check the producer/consumer structure, that
interior values have no other users, and the shapes, dtypes and axes the
semantic op needs. Priority: blocks (attention, MLP, AddNorm) before their parts.
"""
import operator

from .semantic_ir import Lowering, Match, Pattern, register

BF16_TOL = {'bfloat16': (1e-2, 1e-2), 'float32': (1e-5, 1e-5)}
VIEW_OPS = {'aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default', 'aten.transpose.int',
            'aten.permute.default', 'aten.contiguous.default', 'aten.clone.default', 'aten.unsqueeze.default',
            'aten.squeeze.dim', 'aten.expand.default', 'aten.flatten.using_ints', 'aten.t.default'}
ACTIVATIONS = {'aten.gelu.default': 'GELU', 'aten.silu.default': 'SiLU', 'aten.silu_.default': 'SiLU',
               'aten.relu.default': 'ReLU', 'aten.relu_.default': 'ReLU', 'aten.sigmoid.default': 'Sigmoid',
               'aten.tanh.default': 'Tanh', 'aten.hardswish.default': 'HardSwish', 'aten.hardswish_.default': 'HardSwish',
               'aten.hardtanh.default': 'ReLU6', 'aten.hardtanh_.default': 'ReLU6', 'aten.leaky_relu.default': 'LeakyReLU'}


# ----------------------------------------------------------------- helpers
def t(node):
    return str(getattr(node, 'target', ''))


def is_call(node, *targets):
    return getattr(node, 'op', None) == 'call_function' and t(node) in targets


def val(node):
    return getattr(node, 'meta', {}).get('val')


def shape(node):
    value = val(node)
    return tuple(value.shape) if hasattr(value, 'shape') else None


def dtype(node):
    value = val(node)
    return str(getattr(value, 'dtype', '')).removeprefix('torch.') or None


def value_users(node):
    """Users that consume the value; export's metadata assertions are not consumers."""
    return [u for u in getattr(node, 'users', ()) if t(u) != 'aten._assert_tensor_metadata.default']


def only_user(node):
    users = value_users(node)
    return users[0] if len(users) == 1 else None


def through_views(node, limit=8):
    """Follow a single-input layout chain back to the producing node; return (source, chain)."""
    chain = []
    while is_call(node, *VIEW_OPS) and len(chain) < limit:
        chain.append(node)
        node = node.args[0]
    return node, chain


def scalar(value):
    return value if type(value) in (int, float) else None


def last_axis(axes, rank):
    return list(axes) in ([-1], [rank - 1])


def linear_parts(node):
    """(input, weight, bias) for aten.linear, addmm or matmul/mm + 1D bias add; else None."""
    if is_call(node, 'aten.linear.default'):
        return node.args[0], node.args[1], node.args[2] if len(node.args) > 2 else node.kwargs.get('bias')
    if is_call(node, 'aten.addmm.default') and not node.kwargs:
        return node.args[1], node.args[2], node.args[0]
    return None


def bf16_only(*names):
    def check(match):
        bad = [r for r in names if r in match.inputs and dtype(match.inputs[r]) != 'bfloat16']
        return f'official kernel is BF16; {", ".join(bad)} is not' if bad else None
    return check


def all_checks(*checks):
    def check(match):
        for c in checks:
            reason = c(match)
            if reason:
                return reason
        return None
    return check


def requires(attr, expected, reason):
    return lambda match: None if match.attrs.get(attr) == expected else reason


# ======================================================== stage 1: common ops
def match_linear_bias(node):
    parts = linear_parts(node)
    if parts is None or parts[2] is None:
        return None
    x, w, b = parts
    if shape(b) is None or len(shape(b)) != 1 or (shape(w) and shape(b)[0] != shape(w)[0]):
        return None
    return Match([node], {'input': x, 'weight': w, 'bias': b}, node, {'out_features': shape(b)[0]})


def match_linear_activation(node):
    if t(node) not in ACTIVATIONS:
        return None
    producer = node.args[0]
    parts = linear_parts(producer)
    if parts is None or only_user(producer) is not node:
        return None
    x, w, b = parts
    attrs = {'activation': ACTIVATIONS[t(node)], 'bias': b is not None}
    if t(node) == 'aten.gelu.default':
        attrs['approximate'] = node.kwargs.get('approximate', node.args[1] if len(node.args) > 1 else 'none')
    return Match([producer, node], {'input': x, 'weight': w, **({'bias': b} if b is not None else {})}, node, attrs)


def _norm_input(node):
    """x for aten.layer_norm / aten.rms_norm over the last axis; else None."""
    if is_call(node, 'aten.layer_norm.default', 'aten.rms_norm.default'):
        x, normalized = node.args[0], node.args[1]
        if shape(x) and list(normalized) == [shape(x)[-1]]:
            return x
    return None


def match_layer_norm(node):
    if is_call(node, 'aten.layer_norm.default') and _norm_input(node) is not None:
        args = list(node.args) + [None] * 5
        return Match([node], {'input': node.args[0], **({'weight': args[2]} if args[2] is not None else {}),
                              **({'bias': args[3]} if args[3] is not None else {})}, node,
                     {'eps': args[4] if args[4] is not None else 1e-5, 'form': 'aten', 'rank': len(shape(node.args[0]))})
    # Model-written: (x - mean) * rsqrt(var + eps) [* w + b], var as mean((x - mean)^2) or aten.var.
    if not is_call(node, 'aten.mul.Tensor'):
        return None
    for centered, rs in (node.args, node.args[::-1]):
        if not (is_call(centered, 'aten.sub.Tensor') and is_call(rs, 'aten.rsqrt.default')):
            continue
        x, mean = centered.args
        add = rs.args[0]
        if not (is_call(mean, 'aten.mean.dim') and mean.args[0] is x and is_call(add, 'aten.add.Tensor', 'aten.add.Scalar')):
            continue
        var, eps = add.args
        if scalar(eps) is None:
            continue
        if is_call(var, 'aten.var.correction', 'aten.var.dim'):
            stats = [var]
        elif is_call(var, 'aten.mean.dim') and is_call(var.args[0], 'aten.pow.Tensor_Scalar') and var.args[0].args[0] is centered:
            stats = [var, var.args[0]]
        else:
            continue
        nodes = [mean, centered, *stats, add, rs, node]
        out, inputs = node, {'input': x}
        scale = only_user(node)
        if is_call(scale, 'aten.mul.Tensor'):
            nodes.append(scale); out = scale; inputs['weight'] = scale.args[1] if scale.args[0] is node else scale.args[0]
            shift = only_user(scale)
            if is_call(shift, 'aten.add.Tensor'):
                nodes.append(shift); out = shift; inputs['bias'] = shift.args[1] if shift.args[0] is scale else shift.args[0]
        return Match(nodes, inputs, out, {'eps': eps, 'form': 'model_written', 'rank': len(shape(x) or ())})
    return None


def match_rms_norm(node):
    if is_call(node, 'aten.rms_norm.default') and _norm_input(node) is not None:
        args = list(node.args) + [None] * 4
        return Match([node], {'input': node.args[0], **({'weight': args[2]} if args[2] is not None else {})}, node,
                     {'eps': args[3], 'form': 'aten'})
    if not is_call(node, 'aten.mul.Tensor'):
        return None
    for h, rs in (node.args, node.args[::-1]):
        if not is_call(rs, 'aten.rsqrt.default') or not is_call(rs.args[0], 'aten.add.Tensor', 'aten.add.Scalar'):
            continue
        add = rs.args[0]
        mean, eps = add.args
        if not (is_call(mean, 'aten.mean.dim') and scalar(eps) is not None and is_call(mean.args[0], 'aten.pow.Tensor_Scalar')):
            continue
        power = mean.args[0]
        source = power.args[0]
        # The scaled tensor must be the squared one (possibly through an FP32 cast of the same value).
        same = source is h or (is_call(source, 'aten.to.dtype', 'aten._to_copy.default') and source.args[0] is h) \
            or (is_call(h, 'aten.to.dtype', 'aten._to_copy.default') and h.args[0] is source)
        if power.args[1] != 2 or not same or not last_axis(mean.args[1], len(shape(source) or ())):
            continue
        nodes, out, inputs = [power, mean, add, rs, node], node, {'input': h}
        # Optional: cast back and weight multiply (HF Llama/Qwen/Gemma).
        nxt = only_user(node)
        if is_call(nxt, 'aten.to.dtype', 'aten._to_copy.default'):
            nodes.append(nxt); out = nxt; nxt = only_user(nxt)
        if is_call(nxt, 'aten.mul.Tensor'):
            other = nxt.args[1] if nxt.args[0] is out else nxt.args[0]
            if shape(other) and len(shape(other)) == 1:
                nodes.append(nxt); out = nxt; inputs['weight'] = other
        return Match(nodes, inputs, out, {'eps': eps, 'form': 'model_written', 'statistics_dtype': dtype(source),
                                          'scales_statistics_input': source is h})
    return None


def _residual_norm(node, norm_matcher):
    """add(x, y) whose result feeds a norm: AddNorm keeps the norm's own operands and attributes."""
    if not is_call(node, 'aten.add.Tensor') or len(node.args) != 2 or not all(hasattr(a, 'meta') for a in node.args):
        return None
    for user in value_users(node):
        norm = norm_matcher(user)
        if norm is None:
            for later in user.users:  # model-written norms anchor at their final multiply
                norm = norm_matcher(later) if norm is None else norm
        source = norm.inputs.get('input') if norm is not None else None
        if is_call(source, 'aten.to.dtype', 'aten._to_copy.default'):  # HF norms cast the sum to FP32 first
            source = source.args[0]
        if norm is not None and source is node:
            inputs = dict(norm.inputs, residual=node.args[0], input=node, branch=node.args[1])
            return Match([node, *norm.nodes], inputs, norm.output,
                         dict(norm.attrs, residual_out_used=len(value_users(node)) > 1))
    return None


def match_residual_layer_norm(node):
    return _residual_norm(node, match_layer_norm)


def match_residual_rms_norm(node):
    return _residual_norm(node, match_rms_norm)


def match_softmax(node):
    if is_call(node, 'aten.softmax.int', 'aten._softmax.default', 'aten._safe_softmax.default'):
        return Match([node], {'input': node.args[0]}, node, {'dim': node.args[1], 'form': 'aten'})
    # exp(x - amax(x)) / sum(exp(...))
    if not is_call(node, 'aten.div.Tensor'):
        return None
    exp, total = node.args
    if not (is_call(exp, 'aten.exp.default') and is_call(total, 'aten.sum.dim_IntList') and total.args[0] is exp):
        return None
    centered = exp.args[0]
    if not is_call(centered, 'aten.sub.Tensor') or not is_call(centered.args[1], 'aten.amax.default'):
        return None
    x = centered.args[0]
    if centered.args[1].args[0] is not x:
        return None
    return Match([centered.args[1], centered, exp, total, node], {'input': x}, node,
                 {'dim': total.args[1], 'form': 'model_written'})


def match_activation(node):
    if t(node) in ACTIVATIONS:
        return Match([node], {'input': node.args[0]}, node, {'activation': ACTIVATIONS[t(node)], 'form': 'aten'})
    if is_call(node, 'aten.mul.Tensor'):
        for x, gate in (node.args, node.args[::-1]):
            if is_call(gate, 'aten.sigmoid.default') and gate.args[0] is x and only_user(gate) is node:
                return Match([gate, node], {'input': x}, node, {'activation': 'SiLU', 'form': 'model_written'})
    return None


def _glu(node, gate_ops):
    if not is_call(node, 'aten.mul.Tensor') or len(node.args) != 2:
        return None
    for activated, up in (node.args, node.args[::-1]):
        if t(activated) in gate_ops and only_user(activated) is node:
            gate = activated.args[0]
            gp, up_parts = linear_parts(gate), linear_parts(up)
            if gp and up_parts and gp[0] is up_parts[0] and only_user(gate) is activated and only_user(up) is node:
                nodes, out = [gate, activated, up, node], node
                down = only_user(node)
                dp = linear_parts(down) if down is not None else None
                inputs = {'input': gp[0], 'gate_weight': gp[1], 'up_weight': up_parts[1]}
                if dp and dp[0] is node:
                    nodes.append(down); out = down; inputs['down_weight'] = dp[1]
                return Match(nodes, inputs, out, {'form': 'two_linears', 'bias': any(p[2] is not None for p in (gp, up_parts)),
                                                  'with_down': 'down_weight' in inputs})
            # Fused gate-up projection: chunk/split of one linear output.
            if is_call(gate, operator_getitem()) and is_call(up, operator_getitem()) and gate.args[0] is up.args[0]:
                split = gate.args[0]
                if is_call(split, 'aten.split.Tensor', 'aten.chunk.default', 'aten.split_with_sizes.default'):
                    return Match([split, gate, up, activated, node], {'input': split.args[0]}, node, {'form': 'split'})
    return None


def operator_getitem():
    return str(operator.getitem)


def match_swiglu(node):
    return _glu(node, {'aten.silu.default', 'aten.silu_.default'})


def match_geglu(node):
    found = _glu(node, {'aten.gelu.default'})
    if found is not None:
        act = next(n for n in found.nodes if t(n) == 'aten.gelu.default')
        found.attrs['approximate'] = act.kwargs.get('approximate', act.args[1] if len(act.args) > 1 else 'none')
    return found


def match_cast_roundtrip(node):
    """BF16 -> FP32 -> BF16 with nothing between: exactly the identity."""
    if not is_call(node, 'aten.to.dtype', 'aten._to_copy.default'):
        return None
    inner = node.args[0]
    if not is_call(inner, 'aten.to.dtype', 'aten._to_copy.default') or only_user(inner) is not node:
        return None
    source = inner.args[0]
    if dtype(source) == dtype(node) and dtype(inner) == 'float32' and dtype(source) in ('bfloat16', 'float16'):
        return Match([inner, node], {'input': source}, node, {'via': 'float32', 'dtype': dtype(node)})
    return None


def match_layout_chain(node):
    """Two or more single-use layout ops in a row (view/reshape/transpose/permute/contiguous)."""
    if not is_call(node, *VIEW_OPS) or is_call(only_user(node), *VIEW_OPS):
        return None
    source, chain = through_views(node)
    interior_ok = all(only_user(n) is not None for n in chain[1:])
    if len(chain) < 2 or not interior_ok:
        return None
    ops = [t(n).split('.')[1] for n in reversed(chain)]
    return Match(list(reversed(chain)), {'input': source}, node, {'ops': ops, 'length': len(chain)})


# ================================================= stage 2: model structures
def _kv_heads(node):
    """Heads of K/V before HF repeat_kv (expand of an unsqueezed head axis) or the plain head count."""
    source, chain = through_views(node)
    for item in chain:
        if is_call(item, 'aten.expand.default'):
            before = shape(item.args[0])
            if before and len(before) == 5:
                return before[1], 'repeat_kv'
    if is_call(source, 'aten.repeat_interleave.self_int'):
        return shape(source.args[0])[1], 'repeat_interleave'
    s = shape(node)
    return (s[1] if s and len(s) == 4 else None), 'plain'


def _attention_kind(q_heads, kv_heads):
    if not q_heads or not kv_heads or q_heads == kv_heads:
        return 'MHA'
    return 'MQA' if kv_heads == 1 else 'GQA'


def _mask_kind(mask):
    if mask is None:
        return None
    seen, frontier = set(), [mask]
    while frontier and len(seen) < 32:
        node = frontier.pop()
        if node in seen or not hasattr(node, 'args'):
            continue
        seen.add(node)
        if is_call(node, 'aten.tril.default', 'aten.triu.default'):
            return 'causal'
        frontier.extend(a for a in node.args if hasattr(a, 'op'))
    return 'explicit'


def match_attention(node):
    """aten.scaled_dot_product_attention, or matmul -> [scale] -> [mask] -> softmax -> matmul."""
    if is_call(node, 'aten.scaled_dot_product_attention.default'):
        args = list(node.args) + [None] * 8
        q, k, v, mask = args[:4]
        is_causal = node.kwargs.get('is_causal', args[5] or False)
        gqa = node.kwargs.get('enable_gqa', args[7] or False)
        kv, how = _kv_heads(k)
        q_heads = shape(q)[1] if shape(q) and len(shape(q)) == 4 else None
        mask = node.kwargs.get('attn_mask', mask)
        return Match([node], {'query': q, 'key': k, 'value': v, **({'mask': mask} if mask is not None else {})}, node,
                     {'form': 'aten_sdpa', 'kind': _attention_kind(q_heads, kv), 'q_heads': q_heads, 'kv_heads': kv,
                      'kv_expansion': how if gqa or how != 'plain' else None,
                      'causal': bool(is_causal) or _mask_kind(mask) == 'causal', 'masked': mask is not None,
                      'scale': node.kwargs.get('scale', args[6]), 'dropout_p': node.kwargs.get('dropout_p', args[4] or 0.0)})
    if not is_call(node, 'aten.matmul.default', 'aten.bmm.default'):
        return None
    probs, v = node.args
    soft = probs
    nodes = [node]
    if is_call(soft, 'aten.dropout.default') and soft.args[2] is False:
        nodes.append(soft); soft = soft.args[0]
    if not is_call(soft, 'aten.softmax.int', 'aten._softmax.default', 'aten._safe_softmax.default') or only_user(soft) not in (node, *nodes):
        return None
    nodes.append(soft)
    scores, mask, scale = soft.args[0], None, None
    if is_call(scores, 'aten.add.Tensor') and only_user(scores) is soft:
        nodes.append(scores); scores, mask = scores.args
    if is_call(scores, 'aten.mul.Tensor', 'aten.div.Tensor') and scalar(scores.args[1]) is not None and only_user(scores):
        scale = scores.args[1] if 'mul' in t(scores) else 1.0 / scores.args[1]
        nodes.append(scores); scores = scores.args[0]
    if not is_call(scores, 'aten.matmul.default', 'aten.bmm.default') or only_user(scores) is None:
        return None
    q, kt = scores.args
    nodes.append(scores)
    k = kt.args[0] if is_call(kt, 'aten.transpose.int', 'aten.permute.default', 'aten.t.default') else kt
    kv, how = _kv_heads(k)
    q_heads = shape(q)[1] if shape(q) and len(shape(q)) == 4 else None
    return Match(list(reversed(nodes)), {'query': q, 'key': k, 'value': v, **({'mask': mask} if mask is not None else {})},
                 node, {'form': 'model_written', 'kind': _attention_kind(q_heads, kv), 'q_heads': q_heads, 'kv_heads': kv,
                        'kv_expansion': how if how != 'plain' else None, 'causal': _mask_kind(mask) == 'causal',
                        'masked': mask is not None, 'scale': scale})


def match_rope(node):
    """(x * cos) + (rotate_half(x) * sin), rotate_half(x) = cat(-x[..., d/2:], x[..., :d/2])."""
    if not is_call(node, 'aten.add.Tensor'):
        return None
    for a, b in (node.args, node.args[::-1]):
        if not (is_call(a, 'aten.mul.Tensor') and is_call(b, 'aten.mul.Tensor')):
            continue
        for rot, sin in (b.args, b.args[::-1]):
            if not is_call(rot, 'aten.cat.default') or len(rot.args[0]) != 2:
                continue
            neg, first = rot.args[0]
            if not (is_call(neg, 'aten.neg.default') and is_call(neg.args[0], 'aten.slice.Tensor') and is_call(first, 'aten.slice.Tensor')):
                continue
            x = first.args[0]
            if neg.args[0].args[0] is not x or x not in a.args:
                continue
            cos = a.args[1] if a.args[0] is x else a.args[0]
            return Match([first, neg.args[0], neg, rot, b, a, node], {'input': x, 'cos': cos, 'sin': sin}, node,
                         {'head_dim': shape(x)[-1] if shape(x) else None, 'style': 'rotate_half'})
    return None


def _projection(node, depth=14):
    """Nearest linear that produced an attention operand (through views, RoPE, q/k norms, splits)."""
    frontier, seen = [node], set()
    for _ in range(depth):
        following = []
        for item in frontier:
            if item in seen or not hasattr(item, 'op') or item.op != 'call_function':
                continue
            seen.add(item)
            if linear_parts(item):
                return item
            if is_call(item, operator_getitem()):  # q/k/v = split(one linear)
                following.append(item.args[0]); continue
            following.extend(a for a in item.args if hasattr(a, 'op') and shape(a) and len(shape(a)) >= 2)
        frontier = following
    return None


def match_qkv_projection(node):
    """Three projections of one input that feed one attention's query, key and value."""
    found = match_attention(node)
    if found is None:
        return None
    projections = [_projection(found.inputs[r]) for r in ('query', 'key', 'value')]
    if None in projections or len(set(projections)) != 3:
        fused = projections[0] if projections[0] is not None and len(set(projections)) == 1 else None
        if fused is not None:
            return Match([fused], {'input': linear_parts(fused)[0], 'weight': linear_parts(fused)[1]}, fused,
                         {'form': 'fused_qkv'})
        return None
    sources = {linear_parts(p)[0] for p in projections}
    if len(sources) != 1:
        return None
    weights = [linear_parts(p)[1] for p in projections]
    return Match(projections, {'input': sources.pop(), 'q_weight': weights[0], 'k_weight': weights[1], 'v_weight': weights[2]},
                 projections[-1], {'form': 'three_linears', 'out_features': [shape(w)[0] if shape(w) else None for w in weights],
                                   'bias': [linear_parts(p)[2] is not None for p in projections]})


def match_conv_bn_act(node):
    if not is_call(node, 'aten.conv2d.default', 'aten.convolution.default') or only_user(node) is None:
        return None
    nodes, out, attrs = [node], node, {'groups': node.args[6] if len(node.args) > 6 else 1}
    bn = only_user(node)
    if is_call(bn, 'aten.batch_norm.default', 'aten._native_batch_norm_legit_no_training.default'):
        out = bn if t(bn) == 'aten.batch_norm.default' else None
        if out is None:
            item = only_user(bn)
            out = item if is_call(item, operator_getitem()) else None
        if out is None:
            return None
        nodes += [bn] + ([out] if out is not bn else [])
        attrs['batch_norm'] = True
    act = only_user(out)
    if act is not None and t(act) in ACTIVATIONS:
        nodes.append(act); out = act; attrs['activation'] = ACTIVATIONS[t(act)]
    elif is_call(act, 'aten.mul.Tensor') and any(is_call(a, 'aten.sigmoid.default') and a.args[0] is out for a in act.args):
        nodes += [a for a in act.args if is_call(a, 'aten.sigmoid.default')] + [act]; out = act; attrs['activation'] = 'SiLU'
    if len(nodes) == 1:
        return None
    return Match(nodes, {'input': node.args[0], 'weight': node.args[1]}, out, attrs)


def match_depthwise_separable(node):
    """Depthwise conv (groups == input channels > 1) whose result feeds a 1x1 conv."""
    if not is_call(node, 'aten.conv2d.default'):
        return None
    groups = node.args[6] if len(node.args) > 6 else 1
    channels = shape(node.args[0])[1] if shape(node.args[0]) else None
    if groups <= 1 or groups != channels:
        return None
    nodes, cursor = [node], node
    for _ in range(3):  # optional BN / activation between
        nxt = only_user(cursor)
        if nxt is None:
            return None
        if is_call(nxt, 'aten.conv2d.default'):
            kernel = shape(nxt.args[1])
            if kernel and kernel[2:] == (1, 1) and (nxt.args[6] if len(nxt.args) > 6 else 1) == 1:
                nodes.append(nxt)
                return Match(nodes, {'input': node.args[0]}, nxt, {'channels': channels})
            return None
        nodes.append(nxt); cursor = nxt
    return None


def match_sppf(node):
    """cat of x and its chained max pools (YOLO SPPF) or parallel pools (SPP)."""
    if not is_call(node, 'aten.cat.default'):
        return None
    parts = list(node.args[0])
    pools = [p for p in parts if is_call(p, 'aten.max_pool2d.default')]
    if len(pools) < 2:
        return None
    chained = all(p.args[0] in parts for p in pools)
    parallel = len({p.args[0] for p in pools}) == 1
    if not (chained or parallel):
        return None
    base = next(p for p in parts if not is_call(p, 'aten.max_pool2d.default')) if len(pools) < len(parts) else pools[0].args[0]
    return Match(pools + [node], {'input': base}, node, {'pools': len(pools), 'form': 'SPPF' if chained and not parallel else 'SPP'})


def match_pixel_shuffle(node):
    if is_call(node, 'aten.pixel_shuffle.default', 'aten.pixel_unshuffle.default'):
        return Match([node], {'input': node.args[0]}, node, {'factor': node.args[1], 'form': 'aten'})
    return None


def match_fpn_merge(node):
    """Upsampled coarse feature added to / concatenated with a lateral feature."""
    if not is_call(node, 'aten.add.Tensor', 'aten.cat.default'):
        return None
    parts = list(node.args[0]) if t(node) == 'aten.cat.default' else list(node.args)
    ups = [p for p in parts if is_call(p, 'aten.upsample_nearest2d.vec', 'aten.upsample_bilinear2d.vec',
                                        'aten.upsample_nearest2d.default', 'aten.upsample_bilinear2d.default')]
    if len(ups) != 1 or len(parts) < 2 or only_user(ups[0]) is not node:
        return None
    return Match([ups[0], node], {'coarse': ups[0].args[0]}, node, {'merge': t(node).split('.')[1]})


def match_grid_sample(node):
    if is_call(node, 'aten.grid_sampler.default', 'aten.grid_sampler_2d.default'):
        return Match([node], {'input': node.args[0], 'grid': node.args[1]}, node, {})
    return None


def match_msdeform_attn(node):
    """Several grid samples whose results are weighted and summed (deformable attention)."""
    if not is_call(node, 'aten.sum.dim_IntList'):
        return None
    weighted = node.args[0]
    if not is_call(weighted, 'aten.mul.Tensor'):
        return None
    frontier, seen, samples = list(weighted.args), set(), []
    while frontier and len(seen) < 64:
        item = frontier.pop()
        if item in seen or not hasattr(item, 'op'):
            continue
        seen.add(item)
        if is_call(item, 'aten.grid_sampler.default', 'aten.grid_sampler_2d.default'):
            samples.append(item); continue
        if is_call(item, 'aten.stack.default', 'aten.cat.default'):
            frontier.extend(item.args[0]); continue
        if is_call(item, *VIEW_OPS):
            frontier.append(item.args[0])
    if not samples:
        return None
    return Match([*samples, weighted, node], {'value': samples[0].args[0], 'weights': weighted.args[1]}, node,
                 {'levels': len(samples)})


def match_roi_align(node):
    if t(node) in ('torchvision.roi_align.default', 'torchvision.roi_pool.default', 'torchvision.ps_roi_align.default'):
        return Match([node], {'input': node.args[0], 'boxes': node.args[1]}, node, {'op': t(node).split('.')[1]})
    return None


def match_gather_reduce(node):
    """gather/index_select/index -> [mul] -> sum."""
    if not is_call(node, 'aten.sum.dim_IntList', 'aten.sum.default'):
        return None
    item, nodes = node.args[0], [node]
    if is_call(item, 'aten.mul.Tensor') and only_user(item) is node:
        nodes.append(item)
        item = next((a for a in item.args if is_call(a, 'aten.gather.default', 'aten.index_select.default', 'aten.index.Tensor')), None)
    if not is_call(item, 'aten.gather.default', 'aten.index_select.default', 'aten.index.Tensor') or only_user(item) is None:
        return None
    nodes.append(item)
    return Match(list(reversed(nodes)), {'source': item.args[0]}, node, {'gather': t(item).split('.')[1], 'weighted': len(nodes) == 3})


def match_embedding(node):
    if is_call(node, 'aten.embedding.default'):
        weight = node.args[0]
        tied = any(linear_parts(u) and linear_parts(u)[1] is weight for u in weight.users)
        return Match([node], {'weight': weight, 'indices': node.args[1]}, node, {'tied_output': bool(tied)})
    return None


def match_kv_cache_update(node):
    """Writes into a cache tensor: index_put / index_copy / slice_scatter / copy_ on a placeholder."""
    if not is_call(node, 'aten.index_put.default', 'aten.index_put_.default', 'aten.index_copy.default',
                   'aten.index_copy_.default', 'aten.slice_scatter.default', 'aten.copy_.default'):
        return None
    cache = node.args[0]
    if getattr(cache, 'op', None) != 'placeholder':
        return None
    return Match([node], {'cache': cache}, node, {'write': t(node).split('.')[1]})


def match_moe_routing(node):
    """topk over router logits followed by softmax (or softmax then topk)."""
    if not is_call(node, 'aten.topk.default'):
        return None
    users = [u for u in node.users if is_call(u, operator_getitem())]
    after = [only_user(u) for u in users]
    if any(is_call(a, 'aten.softmax.int', 'aten._softmax.default') for a in after if a is not None):
        return Match([node], {'logits': node.args[0]}, node, {'k': node.args[1], 'order': 'topk_softmax'})
    if is_call(node.args[0], 'aten.softmax.int', 'aten._softmax.default'):
        return Match([node], {'logits': node.args[0].args[0]}, node, {'k': node.args[1], 'order': 'softmax_topk'})
    return None


# ================================================================= lowerings
def _official_sdpa(match):
    a = match.attrs
    if a.get('form') != 'aten_sdpa':
        return 'model-written attention must first be restored to aten SDPA'
    if a['kind'] != 'MHA':
        return f"{a['kind']} needs K/V expansion; official attention_kernel takes equal heads"
    if a.get('dropout_p'):
        return 'dropout is not routed'
    return bf16_only('query', 'key', 'value')(match)


# Measured on RNGD, SDK 2026.4.0 (2026-11-29): the whole-graph import (npu-torch-common dfg_import/marker_ops)
# fails on a preserved aten.rms_norm or aten.scaled_dot_product_attention. Re-enable after a newer SDK passes.
SDK_REFUSES_PRESERVED = 'SDK 2026.4.0 importer refuses this preserved op (NPU-verified); the decomposed form compiles'

ATTENTION = (
    Lowering('official_kernel', 'sdpa', 'tcl.examples.attention.attention_kernel', _official_sdpa),
    Lowering('preserve_aten', 'aten.scaled_dot_product_attention.default', 'direct SDK route keeps SDPA whole',
             lambda m: SDK_REFUSES_PRESERVED),
    Lowering('furyno5_tcl', 'static_sdpa', 'existing FuryNo5 static SDPA rule'),
    Lowering('graph_rewrite', 'gqa_kv', 'drop the repeat_kv copies; SDPA(enable_gqa=True) takes the K/V heads',
             lambda m: None if m.attrs.get('kind') in ('GQA', 'MQA') and m.attrs.get('form') == 'aten_sdpa'
             and m.attrs.get('kv_expansion') == 'repeat_kv' else 'needs aten SDPA fed by HF repeat_kv'),
    Lowering('pending', 'gqa_attention', 'GQA/MQA kernel layout (kernels.common.attention.sdpa_bf16_sharded)',
             lambda m: None if m.attrs.get('kind') in ('GQA', 'MQA') else 'not grouped'),
    Lowering('decompose', 'matmul_softmax_matmul'),
)
LAYER_NORM = (
    Lowering('official_kernel', 'layer_norm', 'kernels.common.layer_norm_{2,3}d_bf16_last_naive',
             all_checks(requires('form', 'aten', 'model-written LayerNorm must first be restored'),
                        lambda m: None if {'weight', 'bias'} <= set(m.inputs) else 'needs weight and bias',
                        lambda m: None if m.attrs.get('rank') in (2, 3) else 'official kernel is 2D or 3D',
                        bf16_only('input', 'weight', 'bias'))),
    Lowering('preserve_aten', 'aten.layer_norm.default', 'SDK importer refused native_layer_norm before; verify first',
             requires('form', 'aten', 'not an aten layer_norm')),
    Lowering('decompose', 'public_layer_norm'),
)
RMS_NORM = (
    Lowering('preserve_aten', 'aten.rms_norm.default', 'semantic_ops.recover_rms_norm restores the FP32 core',
             all_checks(lambda m: None if m.attrs.get('form') == 'aten' or (m.attrs.get('statistics_dtype') == 'float32'
                                                                         and m.attrs.get('scales_statistics_input'))
                        else 'only h * rsqrt(mean(h**2)) on one FP32 tensor is restored bitwise',
                        lambda m: SDK_REFUSES_PRESERVED)),
    Lowering('pending', 'rms_norm_bf16_naive', 'kernels.common.rms_norm (tensor_operation; needs a FuryNo5 @tcl.kernel)'),
    Lowering('decompose', 'pow_mean_rsqrt_mul'),
)
SWIGLU = (
    Lowering('official_kernel', 'swiglu_mlp', 'kernels.common.naive.dense_mlp_bf16_naive',
             all_checks(requires('form', 'two_linears', 'needs separate gate and up projections'),
                        requires('with_down', True, 'needs the down projection in the block'),
                        requires('bias', False, 'official MLP kernel has no bias'),
                        bf16_only('input', 'gate_weight', 'up_weight', 'down_weight'))),
    Lowering('furyno5_tcl', 'mlp_regions', 'existing linear -> mul -> linear region fusion (region_fusion=partial)'),
    Lowering('decompose', 'linear_silu_mul'),
)
LINEAR = (
    Lowering('pending', 'einsum_dpe_bias', 'kernels.common.contract.einsum_dpe_bias(_gelu/_silu)'),
    Lowering('preserve_aten', 'aten.linear.default', 'keeps the bias inside one contraction',
             lambda m: None if 'bias' not in m.inputs or dtype(m.inputs.get('input')) != 'bfloat16'
             else 'biased BF16 addmm import gap was recorded; verify first'),
    Lowering('furyno5_tcl', 'linear', 'existing FuryNo5 linear/contraction rules'),
)
GENERIC = (Lowering('furyno5_tcl', 'existing_rules'), Lowering('decompose', 'aten'))


def _register_all():
    p = register
    # stage 1
    p(Pattern('linear.bias', 'Linear + Bias', 1, 'linear', 'GEMMBias', match_linear_bias, LINEAR, BF16_TOL, priority=40))
    p(Pattern('linear.activation', 'Linear + Activation', 1, 'linear', 'FusedLinear', match_linear_activation, LINEAR, BF16_TOL, priority=45))
    p(Pattern('norm.layer', 'LayerNorm', 1, 'norm', 'LayerNorm', match_layer_norm, LAYER_NORM, BF16_TOL, priority=60))
    p(Pattern('norm.rms', 'RMSNorm', 1, 'norm', 'RMSNorm', match_rms_norm, RMS_NORM, BF16_TOL, priority=60))
    p(Pattern('norm.residual_layer', 'Residual + LayerNorm', 1, 'norm', 'AddNorm', match_residual_layer_norm,
              (Lowering('pending', 'fused_add_layer_norm', 'one kernel for the add and the norm'), *LAYER_NORM), BF16_TOL, priority=65))
    p(Pattern('norm.residual_rms', 'Residual + RMSNorm', 1, 'norm', 'AddRMSNorm', match_residual_rms_norm,
              (Lowering('pending', 'fused_add_rms_norm', 'one kernel for the add and the norm'), *RMS_NORM), BF16_TOL, priority=65))
    p(Pattern('softmax', 'Stable Softmax', 1, 'activation', 'Softmax', match_softmax,
              (Lowering('furyno5_tcl', 'softmax_rules'), Lowering('preserve_aten', 'aten._softmax.default')), BF16_TOL, priority=30))
    p(Pattern('activation', 'Activation', 1, 'activation', 'Activation', match_activation, GENERIC, BF16_TOL, priority=10))
    p(Pattern('mlp.swiglu', 'SwiGLU', 1, 'mlp', 'SwiGLU', match_swiglu, SWIGLU, BF16_TOL, priority=80))
    p(Pattern('mlp.geglu', 'GeGLU', 1, 'mlp', 'GeGLU', match_geglu,
              (Lowering('pending', 'geglu_mlp', 'no official dense GeGLU kernel; compose einsum_dpe + gelu_pytorch_tanh'),
               Lowering('decompose', 'linear_gelu_mul')), BF16_TOL, priority=80))
    p(Pattern('layout.cast_roundtrip', 'Redundant Cast', 1, 'layout', 'CastElimination', match_cast_roundtrip,
              (Lowering('graph_rewrite', 'cast_roundtrip', 'BF16 -> FP32 -> BF16 is exactly the identity'),), {}, priority=20))
    p(Pattern('layout.chain', 'Layout Chain', 1, 'layout', 'LayoutPropagation', match_layout_chain,
              (Lowering('furyno5_tcl', 'collapse_dense_view_chains'), Lowering('decompose', 'aten')), {}, priority=5))
    # stage 2
    p(Pattern('attention', 'Attention (MHA/GQA/MQA)', 2, 'attention', 'Attention', match_attention, ATTENTION, BF16_TOL, priority=90))
    p(Pattern('attention.rope', 'Rotary Position Embedding', 2, 'attention', 'RoPE', match_rope,
              (Lowering('furyno5_tcl', 'coarse_rotary'), Lowering('pending', 'mrope', 'kernels.common.mrope'),
               Lowering('decompose', 'aten')), BF16_TOL, priority=85))
    p(Pattern('attention.qkv_projection', 'QKV Projection', 2, 'linear', 'QKVProjection', match_qkv_projection,
              (Lowering('graph_rewrite', 'qkv_fusion', 'concatenate the three weights into one contraction; split keeps the output order',
                        lambda m: None if m.attrs.get('form') == 'three_linears' else 'already one linear'),
               Lowering('decompose', 'three_linears')), BF16_TOL, priority=95))
    p(Pattern('vision.conv_bn_act', 'Conv + BN + Activation', 2, 'vision', 'ConvBNAct', match_conv_bn_act,
              (Lowering('furyno5_tcl', 'coarse_convolution', 'existing conv chain (+SiLU) rule; BN folds in eval'),
               Lowering('pending', 'grouped_conv2d', 'kernels.common.convolution.grouped_conv2d (BF16)'),
               Lowering('decompose', 'aten')), BF16_TOL, priority=70))
    p(Pattern('vision.depthwise_separable', 'Depthwise Separable Conv', 2, 'vision', 'DepthwiseSeparableConv',
              match_depthwise_separable, GENERIC, BF16_TOL, priority=75))
    p(Pattern('vision.fpn_merge', 'FPN Merge', 2, 'vision', 'FeaturePyramid', match_fpn_merge, GENERIC, BF16_TOL, priority=35))
    p(Pattern('vision.sppf', 'SPP/SPPF', 2, 'vision', 'SpatialPyramidPooling', match_sppf, GENERIC, BF16_TOL, priority=55))
    p(Pattern('vision.pixel_shuffle', 'Pixel Shuffle', 2, 'vision', 'PixelShuffle', match_pixel_shuffle, GENERIC, {}, priority=25))
    p(Pattern('vision.msdeform_attn', 'MSDeformAttn', 2, 'vision', 'DeformableAttention', match_msdeform_attn,
              (Lowering('furyno5_tcl', 'spatial_sampling'), Lowering('pending', 'msdeform_attn')), BF16_TOL, priority=88))
    # stage 3
    p(Pattern('vision.grid_sample', 'Grid Sampling', 3, 'vision', 'GridSample', match_grid_sample,
              (Lowering('furyno5_tcl', 'spatial_sampling'),), BF16_TOL, priority=15))
    p(Pattern('vision.roi_align', 'ROIAlign / RoIPool', 3, 'vision', 'ROIAlign', match_roi_align,
              (Lowering('pending', 'roi_align'),), BF16_TOL, priority=15))
    p(Pattern('memory.gather_reduce', 'Gather + Reduce', 3, 'memory', 'GatherReduce', match_gather_reduce,
              (Lowering('pending', 'gather_reduce'), Lowering('decompose', 'aten')), BF16_TOL, priority=50))
    p(Pattern('llm.embedding', 'Token Embedding', 3, 'llm', 'EmbeddingLookup', match_embedding,
              (Lowering('furyno5_tcl', 'embedding_as_index_select'),), {}, priority=15))
    p(Pattern('llm.kv_cache_update', 'KV Cache Update', 3, 'llm', 'KVCacheAppend', match_kv_cache_update,
              (Lowering('pending', 'kv_cache_state', 'stateful: needs the state ABI of the execution plan'),), {},
              stateful=True, priority=15))
    p(Pattern('llm.moe_routing', 'MoE Routing', 3, 'llm', 'ExpertRouting', match_moe_routing,
              (Lowering('pending', 'moe_index', 'kernels.common.blockwise_moe_index'),), BF16_TOL, priority=50))


_register_all()
