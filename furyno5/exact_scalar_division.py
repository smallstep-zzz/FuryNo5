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


def fold_scalar_tensor_operands(exported):
    """Turn `x op c` with a 0-d frozen constant `c` of x's floating dtype into `x op float(c)`.

    PyTorch computes both forms identically (the scalar is widened to opmath, then rounded
    to x's dtype), so the result is bitwise equal. Pointwise rules accept a literal scalar
    but not a rank-0 tensor operand. Only the second operand is folded for sub/div.
    """
    import torch
    from torch.export.graph_signature import InputKind
    aten = torch.ops.aten
    scalar_forms = {aten.mul.Tensor: aten.mul.Scalar, aten.add.Tensor: aten.add.Scalar,
                    aten.sub.Tensor: aten.sub.Scalar, aten.div.Tensor: aten.div.Scalar}
    frozen = {}
    for spec in exported.graph_signature.input_specs:
        if spec.kind in (InputKind.BUFFER, InputKind.CONSTANT_TENSOR, InputKind.PARAMETER):
            value = exported.state_dict.get(spec.target, exported.constants.get(spec.target))
            if isinstance(value, torch.Tensor):
                frozen[spec.arg.name] = value
    changed = []
    for node in list(exported.graph.nodes):
        if node.op != 'call_function' or node.target not in scalar_forms or len(node.args) != 2 or node.kwargs:
            continue
        positions = (1, 0) if node.target in (aten.mul.Tensor, aten.add.Tensor) else (1,)
        for index in positions:
            constant, other = node.args[index], node.args[1 - index]
            value = frozen.get(getattr(constant, 'name', None)) if getattr(constant, 'op', None) == 'placeholder' else None
            other_value = getattr(other, 'meta', {}).get('val')
            if (value is None or value.ndim != 0 or not value.is_floating_point()
                    or not isinstance(other_value, torch.Tensor) or other_value.ndim == 0
                    or other_value.dtype != value.dtype or not math.isfinite(float(value))):
                continue
            node.target = scalar_forms[node.target]
            node.args = (other, float(value))
            changed.append({'node': node.name, 'scalar': float(value)})
            break
    if changed:
        exported.graph.lint()
        exported.graph_module.recompile()
    return changed
