"""Unregistered public-TCL prefix-scan candidates.

PyTorch's CPU FP32 cumsum accumulates in FP64, left to right. Neither a TCL
``f64`` type nor successful compilation proves that contract on the device.
These factories require a separate exact numerical and execution gate.
"""
from dataclasses import dataclass
from math import prod

from .tcl_layout import _strides


@dataclass(frozen=True)
class PrefixScanProgram:
    dsl: str
    shape: tuple
    dim: int
    strategy: str
    dtype: str = 'float32'
    qualified: bool = False


def build_prefix_scan(spec, attrs):
    """Serialize the installed public ``operation.cumsum`` API's two candidates."""
    if not isinstance(spec, dict) or not isinstance(attrs, dict) or set(attrs)-{'dim', 'strategy'}:
        raise ValueError('prefix scan requires tensor metadata and explicit dimension')
    shape, stride = spec.get('shape'), spec.get('stride')
    if (spec.get('dtype') != 'float32' or not isinstance(shape, (tuple, list))
            or not 1 <= len(shape) <= 5 or any(type(n) is not int or n < 1 for n in shape)
            or not isinstance(stride, (tuple, list)) or len(stride) != len(shape)
            or any(type(s) is not int or (n != 1 and s != d)
                   for n, s, d in zip(shape, stride, _strides(shape)))):
        raise ValueError('prefix scan candidate requires positive dense rank1..5 FP32')
    dim, strategy = attrs.get('dim'), attrs.get('strategy', 'native')
    if type(dim) is not int or not -len(shape) <= dim < len(shape):
        raise ValueError('prefix scan requires a static in-range dimension')
    dim %= len(shape)
    if strategy not in ('native', 'wide'):
        raise ValueError('prefix scan strategy must be native or wide')
    if shape[dim] > 64 or 4*prod(shape) > 1 << 20:
        raise ValueError('prefix scan research budget is axis<=64 and tensor<=1MiB')
    axes = ['B', 'H', 'T', 'C'] if len(shape) == 4 else [f'A{i}' for i in range(len(shape))]
    sizes = dict(zip(axes, shape))
    typed = '[' + ', '.join(axes) + ']/f32'
    source = 'def '+strategy+'<' + ', '.join(f'{a}={sizes[a]}' for a in sorted(sizes)) + '>(\n'
    source += f'    x: {typed}\n) -> {typed}:\n'
    source += ''.join(f'    assert {a} == {sizes[a]}\n' for a in sorted(sizes))
    source += f'    _t0: {typed} = tk.ReduceByVe(\n'
    source += ('        %0 = read(x)\n' if strategy == 'native' else
               '        %0 = read(\n            x,\n            typecast_to=f64,\n        )\n')
    source += f'        %1 = ve.exec(cumsum t[{axes[dim]}] %0)\n'
    source += f'        write.to({typed})\n    )\n    return _t0'
    return PrefixScanProgram(source, tuple(shape), dim, strategy)
