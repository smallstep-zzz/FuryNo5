"""Conservative whole-module adapters for the existing independent L2 oracle."""
import math
import torch
from torch import nn
from . import l2_rules


def _gated(module, x, output):
    layers = [getattr(module, name, None) for name in ('gate_proj', 'up_proj', 'down_proj')]
    act = getattr(module, 'act_fn', None)
    silu = isinstance(act, nn.SiLU) or (
        type(act).__name__ == 'SiLUActivation'
        and type(act).__module__ == 'transformers.activations')
    if not silu or not all(isinstance(layer, nn.Linear) and layer.bias is None for layer in layers):
        return None
    if set(module._modules) != {'gate_proj', 'up_proj', 'down_proj', 'act_fn'}:
        return None
    gate, up, down = layers
    k, intermediate = gate.in_features, gate.out_features
    if (x.ndim not in (2, 3) or x.shape[-1] != k or min(x.shape) < 1
            or (up.in_features, up.out_features) != (k, intermediate)
            or (down.in_features, down.out_features) != (intermediate, k)
            or tuple(output.shape) != tuple(x.shape)):
        return None
    if any(tuple(layer.weight.shape) != (layer.out_features, layer.in_features) for layer in layers):
        return None
    rows = math.prod(x.shape[:-1])
    attrs = {'rows': rows, 'hidden': k, 'intermediate': intermediate, 'activation': 'silu'}
    return 'gated_mlp', attrs, [x.reshape(rows, k), gate.weight, up.weight, down.weight], output.reshape(rows, k)


def _conv(module, x, output):
    children = list(module._modules.values())
    if len(children) != 3 or not all(isinstance(v, kind) for v, kind in zip(children, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU))):
        return None
    conv, bn, _ = children
    if (x.ndim != 4 or min(x.shape) < 1 or x.shape[1] != conv.in_channels
            or conv.groups != 1 or conv.padding_mode != 'zeros' or conv.dilation != (1, 1)
            or not isinstance(conv.padding, tuple) or conv.padding[0] != conv.padding[1]
            or conv.stride[0] != conv.stride[1] or conv.kernel_size[0] != conv.kernel_size[1]
            or not 1 <= conv.kernel_size[0] <= 3 or bn.training or not bn.track_running_stats
            or not bn.affine or bn.running_mean is None or bn.running_var is None
            or bn.num_features != conv.out_channels or bn.eps <= 0):
        return None
    kernel, stride, padding = conv.kernel_size[0], conv.stride[0], conv.padding[0]
    oh, ow = [(v + 2 * padding - kernel) // stride + 1 for v in x.shape[2:]]
    if min(oh, ow) < 1 or tuple(output.shape) != (x.shape[0], conv.out_channels, oh, ow):
        return None
    attrs = dict(in_channels=conv.in_channels, out_channels=conv.out_channels,
                 kernel=kernel, stride=stride, padding=padding, groups=1,
                 bias=conv.bias is not None, eps=bn.eps, training=False, running_statistics=True)
    if (tuple(conv.weight.shape) != (conv.out_channels, conv.in_channels, kernel, kernel)
            or any(tuple(v.shape) != (conv.out_channels,) for v in (bn.running_mean, bn.running_var, bn.weight, bn.bias))
            or conv.bias is not None and tuple(conv.bias.shape) != (conv.out_channels,)):
        return None
    values = [x, conv.weight] + ([] if conv.bias is None else [conv.bias])
    values += [bn.running_mean, bn.running_var, bn.weight, bn.bias]
    return 'conv_bn_relu', attrs, values, output


def module_fixture(module, args, output, *, verify=True):
    """Return the corpus fixture tuple only after a fixed-tolerance oracle pass.

    Observed CPU tensors remain untouched. Unsupported structure, precision or
    endpoint semantics returns None; this adapter never executes the module.
    """
    if (len(args) != 1 or not isinstance(args[0], torch.Tensor)
            or not isinstance(output, torch.Tensor)):
        return None
    candidate = _gated(module, args[0], output) or _conv(module, args[0], output)
    if candidate is None:
        return None
    family, attrs, values, reference = candidate
    if any(v.dtype not in (torch.float32, torch.bfloat16) or v.device.type != 'cpu' for v in [*values, reference]):
        return None
    if reference.dtype != values[0].dtype:
        return None
    if any(v.numel()>8_000_000 for v in [*values,reference]):
        return None
    # The reservoir caller validates selected candidates independently; avoid
    # repeating expensive FP64 products for every unselected model activation.
    if not verify:
        return candidate
    tolerance = 1e-4 if values[0].dtype == torch.float32 else .02
    with torch.no_grad():
        expected, _ = l2_rules.oracle({'family': family, 'attributes': attrs}, values)
        passed = l2_rules.compare(reference, expected, {'atol': tolerance, 'rtol': tolerance})['passed']
    return candidate if passed else None
