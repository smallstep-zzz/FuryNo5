"""Rewrite division by a power-of-two Python scalar as the exactly equal multiplication.

BF16 division has no NPU pointwise rule, while x / c == x * (1 / c) bit for bit when c is a
power of two (1.0 included): the reciprocal is exact and scaling by it only shifts the exponent.
Any other divisor is left alone.
"""
import math


def _power_of_two(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value == 0:
        return False
    mantissa, _ = math.frexp(abs(value))
    return mantissa == 0.5


def lower_exact_scalar_division(exported):
    import torch
    aten = torch.ops.aten
    changed = []
    for node in list(exported.graph.nodes):
        if (node.op != 'call_function' or node.target not in (aten.div.Tensor, aten.div.Scalar)
                or len(node.args) != 2 or node.kwargs or not _power_of_two(node.args[1])):
            continue
        source = node.args[0]
        if not isinstance(source, torch.fx.Node) or source.meta.get('val') is None or not source.meta['val'].is_floating_point():
            continue
        divisor = node.args[1]
        reciprocal = 1.0 / divisor
        normal_min, maximum = 2.0**-126, torch.finfo(torch.float32).max
        if not (normal_min <= abs(divisor) <= maximum and normal_min <= abs(reciprocal) <= maximum):
            continue
        # Output signature entries also refer to this FX node by name.
        node.target = aten.mul.Scalar
        node.args = (source, reciprocal)
        changed.append({'node': node.name, 'divisor': divisor})
    if changed:
        exported.graph.lint()
        exported.graph_module.recompile()
    return changed
