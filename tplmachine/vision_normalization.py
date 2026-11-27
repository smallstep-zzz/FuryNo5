"""Public inference rewrites for dense image BatchNorm and average pooling."""
from operator import getitem

from .tcl_layout import _strides


def _dense_tensor(node, torch, rank, channels_last=False):
    value = node.meta.get('val') if isinstance(node, torch.fx.Node) else None
    if (not isinstance(value, torch.Tensor) or value.ndim != rank
            or value.layout != torch.strided or value.device.type != 'cpu'
            or value.dtype not in (torch.bfloat16, torch.float32) or value.requires_grad
            or any(type(size) is not int or size <= 0 for size in value.shape)
            or tuple(value.stride()) != _strides(value.shape)
            and not (channels_last and value.is_contiguous(memory_format=torch.channels_last))):
        return None
    return value


def _eligible_batch_norm(node, torch, native, *, eval_flag=False):
    args = node.args
    positional_count = 7 + int(eval_flag) if native else 9
    if node.kwargs or len(args) != positional_count:
        return False
    if native:
        if not node.users or any(user.op != 'call_function' or user.target is not getitem
                or len(user.args) != 2 or user.args[0] is not node or user.kwargs
                or type(user.args[1]) is not int or user.args[1] not in (0, 1, 2)
                or (user.args[1] != 0 and user.users) for user in node.users):
            return False
        if eval_flag and args[5] is not False:
            return False
        momentum, eps = args[-2:]
    else:
        if args[5] is not False or type(args[8]) is not bool:
            return False
        momentum, eps = args[6:8]
    limits = torch.finfo(torch.float32)
    if (type(momentum) not in (int, float) or not -float('inf') < momentum < float('inf')
            or type(eps) not in (int, float) or not limits.tiny <= eps <= limits.max):
        return False
    # Per-channel affine arithmetic keeps its meaning in channels-last storage.
    metadata = args[0].meta.get('val') if isinstance(args[0], torch.fx.Node) else None
    rank = metadata.ndim if isinstance(metadata, torch.Tensor) else 0
    if rank not in (2, 3, 4):
        return False
    image = _dense_tensor(args[0], torch, rank, channels_last=rank == 4)
    if image is None:
        return False
    vectors = [_dense_tensor(value, torch, 1) for value in args[1:5] if value is not None]
    return (args[3] is not None and args[4] is not None
            and all(value is not None and tuple(value.shape) == (image.shape[1],)
                    for value in vectors)
            and len({value.dtype for value in vectors}) == 1
            and vectors[0].dtype in (image.dtype, torch.float32))


def _eval_batch_norm(x, weight, bias, mean, variance, momentum, eps):
    """Match contiguous ATen's affine evaluation order with FP32 intermediates."""
    import torch
    alpha = torch.rsqrt(variance.float() + eps)
    if weight is not None:
        alpha = alpha * weight.float()
    intercept = torch.zeros_like(alpha) if bias is None else bias.float()
    beta = intercept - mean.float() * alpha
    channel_shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
    output = x.float() * alpha.reshape(channel_shape) + beta.reshape(channel_shape)
    return output.to(x.dtype), x.new_empty((0,)), x.new_empty((0,))


def _eval_batch_norm_output(x, weight, bias, mean, variance, training, momentum, eps, cudnn_enabled):
    return _eval_batch_norm(x, weight, bias, mean, variance, momentum, eps)[0]


def _adaptive_average(x, output_size):
    import torch

    if tuple(output_size) == (1, 1):
        return x.mean((-2, -1), keepdim=True)
    n, c, h, w = x.shape
    rows, cols = output_size
    horizontal = x.reshape(n*c*h*cols, w//cols).mean(1, dtype=torch.float32)
    vertical = horizontal.reshape(n*c*rows, h//rows, cols).mean(1)
    return vertical.to(x.dtype).reshape(n, c, rows, cols)


def _uniform_adaptive_windows(node, torch):
    if len(node.args) != 2 or node.kwargs:
        return False
    image = _dense_tensor(node.args[0], torch, 4)
    size = node.args[1]
    return (image is not None and isinstance(size, (tuple, list)) and len(size) == 2
            and all(type(n) is int and n > 0 and extent % n == 0
                    for extent, n in zip(image.shape[-2:], size)))


def normalize_eval_batch_norm_schema(exported):
    """Remove schema-only mutations before functionalization for proved eval calls."""
    import torch
    from torch.export.graph_signature import OutputKind

    if any(spec.kind != OutputKind.USER_OUTPUT for spec in exported.graph_signature.output_specs):
        return
    aten = torch.ops.aten
    replacements = [node for node in exported.graph.nodes
                    if node.target == aten._native_batch_norm_legit.default
                    and _eligible_batch_norm(node, torch, True, eval_flag=True)]
    for node in replacements:
        node.target = aten._native_batch_norm_legit_no_training.default
        node.args = node.args[:5] + node.args[6:]
    if replacements:
        exported.graph.lint()
        exported.graph_module.recompile()


def normalize_vision_inference(exported):
    """Reuse pointwise and mean regions for statically qualified inference graphs."""
    import torch
    from torch.export.graph_signature import OutputKind

    if (any(spec.kind != OutputKind.USER_OUTPUT for spec in exported.graph_signature.output_specs)
            or any(node.op not in ('placeholder', 'call_function', 'output')
                   for node in exported.graph.nodes)):
        return exported
    nodes = [node for node in exported.graph.nodes if node.op == 'call_function']
    if any(getattr(getattr(node.target, '_schema', None), 'is_mutable', False) for node in nodes):
        return exported
    aten = torch.ops.aten
    native = aten._native_batch_norm_legit_no_training.default
    composite = aten.batch_norm.default
    averages = (aten.adaptive_avg_pool2d.default, aten._adaptive_avg_pool2d.default)
    batch_norms = [node for node in nodes if node.target in (native, composite)]
    table = {}
    # Decomposition tables apply to every call of an overload, so check every use.
    if batch_norms and all(_eligible_batch_norm(node, torch, node.target == native) for node in batch_norms):
        table.update({native: _eval_batch_norm, composite: _eval_batch_norm_output})
    for target in averages:
        pools = [node for node in nodes if node.target == target]
        if pools and all(_uniform_adaptive_windows(node, torch) for node in pools):
            table[target] = _adaptive_average
    if not table:
        return exported
    return exported.run_decompositions(table)
