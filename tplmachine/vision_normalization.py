"""Public inference rewrites for dense image BatchNorm and average pooling."""
from operator import getitem
from math import prod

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


def _eligible_batch_norm(node, torch, native, *, eval_flag=False, allow_auxiliary=False):
    args = node.args
    positional_count = 7 + int(eval_flag) if native else 9
    if node.kwargs or len(args) != positional_count:
        return False
    if native:
        if not node.users or any(user.op != 'call_function' or user.target is not getitem
                or len(user.args) != 2 or user.args[0] is not node or user.kwargs
                or type(user.args[1]) is not int or user.args[1] not in (0, 1, 2)
                or (not allow_auxiliary and user.args[1] != 0 and user.users) for user in node.users):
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


def _uniform_adaptive_windows(node, torch, axes):
    if len(node.args) != 2 or node.kwargs:
        return False
    image = _dense_tensor(node.args[0], torch, axes+2)
    size = node.args[1]
    return (image is not None and isinstance(size, (tuple, list)) and len(size) == axes
            and all(type(n) is int and n > 0 and extent % n == 0
                    for extent, n in zip(image.shape[2:], size)))


def _native_layer_norm(x, normalized_shape, weight, bias, eps):
    import torch

    width = prod(normalized_shape)
    rows = x.float().reshape(-1, width)
    mean = rows.mean(1, keepdim=True)
    centered = rows - mean
    rstd = torch.rsqrt((centered * centered).mean(1, keepdim=True) + eps)
    value = (centered * rstd).reshape(x.shape)
    if weight is not None:
        value = value * weight.float()
    if bias is not None:
        value = value + bias.float()
    shape = x.shape[:x.ndim-len(normalized_shape)] + (1,)*len(normalized_shape)
    stats_dtype = torch.float32 if any(t is not None and t.dtype == torch.float32 for t in (weight, bias)) else x.dtype
    return value.to(x.dtype), mean.reshape(shape).to(stats_dtype), rstd.reshape(shape).to(stats_dtype)


def _qualified_native_layer_norm(node, torch):
    if len(node.args) != 5 or node.kwargs:
        return False
    source, dims, weight, bias, eps = node.args
    value = source.meta.get('val') if isinstance(source, torch.fx.Node) else None
    if (not isinstance(value, torch.Tensor) or not 1 <= value.ndim <= 5
            or _dense_tensor(source, torch, value.ndim) is None
            or not isinstance(dims, (tuple, list)) or not 1 <= len(dims) <= value.ndim
            or any(type(n) is not int for n in dims) or tuple(dims) != tuple(value.shape[-len(dims):])
            or not 2 <= prod(dims) <= 4096 or prod(value.shape) * 4 > 32 << 20
            or type(eps) not in (int, float) or not 2**-126 <= eps <= torch.finfo(torch.float32).max):
        return False
    for parameter in (weight, bias):
        if parameter is None:
            continue
        metadata = _dense_tensor(parameter, torch, len(dims))
        if metadata is None or tuple(metadata.shape) != tuple(dims) or metadata.dtype != value.dtype:
            return False
    return True


def _extrema(left, right, comparison):
    import torch

    size = torch.broadcast_shapes(left.shape, right.shape)
    if left.shape != size:
        left = torch.ops.aten.expand_copy.default(left, size)
    if right.shape != size:
        right = torch.ops.aten.expand_copy.default(right, size)
    choose_left = torch.isnan(left) | (~torch.isnan(right) & ~comparison(right, left))
    # The left operand wins ties, including mixed signed zeros.
    return torch.where(choose_left, left, right)


def _maximum(left, right):
    import torch
    return _extrema(left, right, torch.gt)


def _minimum(left, right):
    import torch
    return _extrema(left, right, torch.lt)


def _clamp_tensor(x, min=None, max=None):
    result = x if min is None else _maximum(x, min)
    return result if max is None else _minimum(result, max)


def _qualified_tensor_extrema(node, torch):
    if node.kwargs or not 2 <= len(node.args) <= 3 or not isinstance(node.args[0], torch.fx.Node):
        return False
    if all(arg is None for arg in node.args[1:]):
        return False
    result = node.meta.get('val')
    if (not isinstance(result, torch.Tensor) or result.dtype not in (torch.float32, torch.bfloat16)
            or not 1 <= result.ndim <= 5 or any(type(n) is not int or n < 1 for n in result.shape)
            or result.numel() * result.element_size() > 4 << 20):
        return False
    for arg in node.args:
        if arg is None:
            continue
        value = arg.meta.get('val') if isinstance(arg, torch.fx.Node) else None
        if (not isinstance(value, torch.Tensor) or value.dtype != result.dtype or not value.ndim
                or _dense_tensor(arg, torch, value.ndim) is None):
            return False
    return True


def _pairwise_euclidean(left, right, p, compute_mode):
    import torch

    shape = (left.shape[0], right.shape[0], left.shape[1])
    x = torch.ops.aten.expand_copy.default(left.unsqueeze(1), shape)
    y = torch.ops.aten.expand_copy.default(right.unsqueeze(0), shape)
    difference = x - y
    return (difference * difference).sum(dim=-1).sqrt()


def _qualified_euclidean(node, torch):
    if len(node.args) != 4 or node.kwargs or node.args[2] != 2.0 or node.args[3] not in (0, 2):
        return False
    left, right = [_dense_tensor(arg, torch, 2) for arg in node.args[:2]]
    return (left is not None and right is not None and left.dtype == right.dtype == torch.float32
            and left.shape[1] == right.shape[1]
            and left.shape[0]*right.shape[0]*left.shape[1] <= 1 << 18
            and (node.args[3] == 2 or max(left.shape[0], right.shape[0]) <= 25))


def normalize_eval_batch_norm_schema(exported):
    """Remove schema-only mutations before functionalization for proved eval calls."""
    import torch
    from torch.export.graph_signature import OutputKind

    if any(spec.kind != OutputKind.USER_OUTPUT for spec in exported.graph_signature.output_specs):
        return
    aten = torch.ops.aten
    replacements = [node for node in exported.graph.nodes
                    if node.target == aten._native_batch_norm_legit.default
                    and _eligible_batch_norm(node, torch, True, eval_flag=True, allow_auxiliary=True)]
    for node in replacements:
        node.target = aten._native_batch_norm_legit_no_training.default
        node.args = node.args[:5] + node.args[6:]
    if replacements:
        exported.graph.lint()
        exported.graph_module.recompile()


def normalize_vision_inference(exported, *, native_layer_norm=False, empty_outputs=False):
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
    if batch_norms and all(_eligible_batch_norm(node, torch, node.target == native, allow_auxiliary=empty_outputs)
                           for node in batch_norms):
        table.update({native: _eval_batch_norm, composite: _eval_batch_norm_output})
    if native_layer_norm:
        target = aten.native_layer_norm.default
        norms = [node for node in nodes if node.target == target]
        if norms and all(_qualified_native_layer_norm(node, torch) for node in norms):
            table[target] = _native_layer_norm
    for target, implementation in ((aten.maximum.default, _maximum), (aten.minimum.default, _minimum),
                                   (aten.clamp.Tensor, _clamp_tensor)):
        extrema = [node for node in nodes if node.target == target]
        if extrema and all(_qualified_tensor_extrema(node, torch) for node in extrema):
            table[target] = implementation
    distance = aten._cdist_forward.default
    distances = [node for node in nodes if node.target == distance]
    if distances and all(_qualified_euclidean(node, torch) for node in distances):
        table[distance] = _pairwise_euclidean
    for target in averages:
        pools = [node for node in nodes if node.target == target]
        if pools and all(_uniform_adaptive_windows(node, torch, 2) for node in pools):
            table[target] = _adaptive_average
    if not table:
        return exported
    return exported.run_decompositions(table)
