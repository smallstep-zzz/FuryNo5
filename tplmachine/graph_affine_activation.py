"""Expose the inference-only affine and activation boundaries of ATen addmm."""


def lower_affine_activation(exported):
    import torch

    aten = torch.ops.aten
    graph = exported.graph
    lowered = []
    for node in list(graph.nodes):
        if node.op != 'call_function' or node.target != aten._addmm_activation.default:
            continue
        if len(node.args) != 3 or set(node.kwargs) - {'alpha', 'beta', 'use_gelu'}:
            continue
        if (any(type(node.kwargs.get(key, 1)) not in (int, float) or node.kwargs.get(key, 1) != 1
                for key in ('alpha', 'beta')) or type(node.kwargs.get('use_gelu', False)) is not bool):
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
        if (x.ndim != 2 or w.ndim != 2 or tuple(b.shape) != (w.shape[1],)
                or x.shape[1] != w.shape[0] or tuple(output.shape) != (x.shape[0], w.shape[1])
                or not all(t.is_contiguous() for t in (x, b, output))):
            continue
        # Choosing Linear keeps bias inside the contraction before BF16 rounding.
        # The CPU ATen operator then applies GELU or ReLU to that rounded result.
        def emit(op, value, *operands, **kwargs):
            fresh = graph.call_function(op, operands, kwargs)
            fresh.meta = {key: item for key, item in node.meta.items() if key not in ('val', 'tensor_meta')}
            fresh.meta['val'] = value
            return fresh

        with graph.inserting_before(node):
            if (rhs.target == aten.t.default and len(rhs.args) == 1 and not rhs.kwargs
                    and rhs.args[0].meta['val'].is_contiguous()):
                weight = rhs.args[0]
            else:
                transposed = emit(aten.transpose.int, w.transpose(0, 1), rhs, 0, 1)
                weight = emit(aten.clone.default, w.transpose(0, 1).contiguous(), transposed,
                              memory_format=torch.contiguous_format)
            linear = emit(aten.linear.default, aten.linear.default(x, weight.meta['val'], b),
                          lhs, weight, bias)
        node.target = aten.gelu.default if node.kwargs.get('use_gelu', False) else aten.relu.default
        node.args = (linear,)
        node.kwargs = {}
        if rhs.target == aten.t.default and not rhs.users:
            graph.erase_node(rhs)
        lowered.append(node.name)
    if lowered:
        graph.lint()
        exported.graph_module.recompile()
    return lowered
