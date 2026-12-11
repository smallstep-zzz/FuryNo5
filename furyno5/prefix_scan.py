"""Public TCL prefix scans.

PyTorch's CPU FP32 cumsum accumulates in FP64, left to right. Neither a TCL
``f64`` type nor successful compilation proves that contract on the device.
These factories require a separate exact numerical and execution gate.
"""
from dataclasses import dataclass
from math import prod

from .tcl_layout import _dim, _shape, _strides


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


def build_int32_prefix_scan(specs, attrs):
    """Scan unsigned low and signed high limbs, then reconstruct modulo 2**32."""
    if len(specs) != 1 or set(attrs) != {'dim'}:
        raise ValueError('int32 cumsum requires a tensor and a static dimension')
    spec = specs[0]
    shape = _shape(spec['shape'])
    if (spec['dtype'] != 'int32' or not 1 <= len(shape) <= 5
            or tuple(spec['stride']) != _strides(shape)):
        raise ValueError('int32 cumsum requires a dense rank 1..5 int32 input')
    dim = _dim(attrs['dim'], len(shape))
    if shape[dim] > 32768 or prod(shape) * 4 > 32 << 20:
        raise ValueError('int32 cumsum exceeds the exact limb or working-set bound')
    axes = [f'A{i}' for i in range(len(shape))]
    typed = '[' + ', '.join(axes) + ']/i32'
    sizes = dict(zip(axes, shape))
    bindings = ', '.join(f'{axis}={size}' for axis, size in sizes.items())
    lines = [f'def int32_cumsum<{bindings}>(x: {typed}) -> {typed}:']
    lines += [f'    assert {axis} == {size}' for axis, size in sizes.items()]

    def emit(name, values, expression, tactic='Elementwise'):
        lines.append(f'    {name}: {typed} = tk.{tactic}(')
        lines.extend(f'        %{i} = read({value})' for i, value in enumerate(values))
        lines.extend([f'        %{len(values)} = ve.exec({expression})', f'        write.to({typed})', '    )'])

    emit('low', ['x'], '%0 &_i i65535')
    emit('high', ['x'], '%0 >>> i16')
    for limb in ('low', 'high'):
        # Both signed accumulators stay in range for every prefix.
        emit(limb + '_sum', [limb], f'cumsum t[{axes[dim]}] %0', 'ReduceByVe')
    emit('carry', ['low_sum'], '%0 >>> i16')
    emit('high_carry', ['high_sum', 'carry'], '%0 +_fxp %1')
    emit('upper', ['high_carry'], '%0 << i16')
    emit('lower', ['low_sum'], '%0 &_i i65535')
    emit('y', ['upper', 'lower'], '%0 |_i %1')
    return PrefixScanProgram('\n'.join(lines) + '\n    return y\n',
                             shape, dim, 'modular_limbs', dtype='int32', qualified=True)


def compile_int32_prefix_scan(specs, attrs, *, artifact_root):
    from .tcl_compiler import compile_source

    program = build_int32_prefix_scan(specs, attrs)
    contract = {
        'inputs': [dict(specs[0], name='p0', kind='user_input', user_index=0)],
        'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                     'stride': list(_strides(program.shape))}],
        'source_identity': {'kind': 'int32-cumsum', 'dim': program.dim},
        'tcl_rule': 'modular_int32_prefix_scan_v1',
    }
    return compile_source(program.dsl, contract, artifact_root=artifact_root).contract
