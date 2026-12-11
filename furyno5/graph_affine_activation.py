"""Expose the inference-only affine and activation boundaries of ATen addmm."""
from math import isfinite


def lower_affine_activation(exported):
    import torch

    aten = torch.ops.aten
    graph = exported.graph
    lowered = []
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target not in (aten.addmm.default, aten._addmm_activation.default):
            continue
        activated = node.target == aten._addmm_activation.default
        options = {'alpha', 'beta', 'use_gelu'} if activated else {'alpha', 'beta'}
        if len(node.args) != 3 or set(node.kwargs) - options:
            continue
        alpha, beta = (node.kwargs.get(key, 1) for key in ('alpha', 'beta'))
        if (any(type(v) not in (int, float) or abs(v) > torch.finfo(torch.float32).max or not isfinite(v)
                for v in (alpha, beta)) or alpha == 0
                or activated and (alpha != 1 or beta != 1
                                  or type(node.kwargs.get('use_gelu', False)) is not bool)):
            continue
        bias, lhs, rhs = node.args
        if not all(isinstance(n, torch.fx.Node) for n in (lhs, rhs, bias)):
            continue
        args = [n.meta.get('val') for n in (lhs, rhs, bias, node)]
        if not all(isinstance(t, torch.Tensor) and t.device.type == 'cpu'
                   and t.layout == torch.strided and t.dtype in (torch.bfloat16, torch.float32)
                   and t.dtype == args[0].dtype and not t.requires_grad
                   and all(type(d) is int and d > 0 for d in t.shape) for t in args):
            continue
        x, w, b, output = args
        if (x.ndim != 2 or w.ndim != 2 or b.ndim not in (1, 2)
                or x.shape[1] != w.shape[0] or tuple(output.shape) != (x.shape[0], w.shape[1])
                or not all(t.is_contiguous() for t in (x, b, output))):
            continue
        use_linear = tuple(b.shape) == (w.shape[1],) and alpha == beta == 1
        if not use_linear and (activated or not w.is_contiguous()
                               or torch.broadcast_shapes(b.shape, output.shape) != output.shape):
            continue
        # Choosing Linear keeps bias inside the contraction before BF16 rounding.
        # The CPU ATen operator then applies GELU or ReLU to that rounded result.
        def emit(op, value, *operands, **kwargs):
            fresh = graph.call_function(op, operands, kwargs)
            fresh.meta = {key: item for key, item in node.meta.items() if key not in ('val', 'tensor_meta')}
            fresh.meta['val'] = value
            return fresh

        with graph.inserting_before(node):
            if not use_linear:
                def fp32(value):
                    if value.meta['val'].dtype == torch.float32:
                        return value
                    return emit(aten._to_copy.default, value.meta['val'].float(), value, dtype=torch.float32)

                left, right = map(fp32, (lhs, rhs))
                mm = emit(aten.mm.default, aten.mm.default(left.meta['val'], right.meta['val']), left, right)
                if alpha != 1:
                    mm = emit(aten.mul.Scalar, mm.meta['val'] * alpha, mm, alpha)
                combined = mm
                if beta != 0:
                    addend = fp32(bias)
                    if beta != 1:
                        addend = emit(aten.mul.Scalar, addend.meta['val'] * beta, addend, beta)
                    combined = emit(aten.add.Tensor, mm.meta['val'] + addend.meta['val'], mm, addend)
                if output.dtype == torch.bfloat16:
                    replacement = aten._to_copy.default, (combined,), {'dtype': torch.bfloat16}
                else:
                    replacement = combined.target, combined.args, combined.kwargs
                    graph.erase_node(combined)
            else:
                if (rhs.target == aten.t.default and len(rhs.args) == 1 and not rhs.kwargs
                        and rhs.args[0].meta['val'].is_contiguous()):
                    weight = rhs.args[0]
                else:
                    transposed = emit(aten.transpose.int, w.transpose(0, 1), rhs, 0, 1)
                    weight = emit(aten.clone.default, w.transpose(0, 1).contiguous(), transposed,
                                  memory_format=torch.contiguous_format)
                if activated:
                    linear = emit(aten.linear.default, aten.linear.default(x, weight.meta['val'], b),
                                  lhs, weight, bias)
                    activation = aten.gelu.default if node.kwargs.get('use_gelu', False) else aten.relu.default
                    replacement = activation, (linear,), {}
                else:
                    replacement = aten.linear.default, (lhs, weight, bias), {}
        node.target, node.args, node.kwargs = replacement
        if rhs.target == aten.t.default and not rhs.users:
            graph.erase_node(rhs)
        lowered.append(node.name)
    if lowered:
        graph.lint()
        exported.graph_module.recompile()
    return lowered
