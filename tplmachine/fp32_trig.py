"""Full-range FP32 phase reduction using exponent-indexed fixed-point limbs."""

from decimal import Decimal, localcontext
from functools import lru_cache
from math import prod

from .tcl_layout import _dense, _strides

_TWO_PI = '6.2831853071795864769252867665590057683943387987502116419498891846156328125724179972560696506842341359'
_LIMB_BITS = 12
_BASE = 1 << _LIMB_BITS
_MASK = _BASE - 1


@lru_cache(maxsize=1)
def phase_table():
    # For a normal FP32 value x = mantissa * 2**(exponent-150), keep
    # the fractional part of 2**(exponent-150)/(2*pi) in 48 bits.
    with localcontext() as ctx:
        ctx.prec = 94
        values = []
        for e in range(127, 255):
            phase = Decimal(2) ** (e - 150) / Decimal(_TWO_PI)
            fixed = int((phase - int(phase)) * _BASE**4)
            values.extend((fixed >> shift) & _MASK for shift in range(0, 48, _LIMB_BITS))
    return tuple(values)


def trig_geometry(specs, attrs):
    if len(specs) != 1 or attrs not in ({'operation': 'sin'}, {'operation': 'cos'}):
        raise ValueError('FP32 trig requires a single input and a known operation')
    spec = specs[0]
    shape = tuple(spec['shape'])
    if (spec['dtype'] != 'float32' or not 1 <= len(shape) <= 5
            or any(type(n) is not int or n < 1 for n in shape)
            or len(spec['stride']) != len(shape)
            or any(type(n) is not int or n < 0 for n in spec['stride'])
            or not _dense(shape, spec['stride'])
            or prod(shape) > 32768):
        raise ValueError('FP32 trig requires a dense static tensor of at most 32768 elements')
    return shape


def build_fp32_trig(specs, attrs):
    shape = trig_geometry(specs, attrs)
    axes = ', '.join(f'A{i}' for i in range(len(shape)))
    bindings = ', '.join(f'A{i}={n}' for i, n in enumerate(shape))
    vector = ','.join(map(str, phase_table()))
    lines = [f'def full_range_trig<{bindings}, N={prod(shape)}, E=128, L=4>('
             f'x: [{axes}]/f32, N: Axis, E: Axis, L: Axis) -> [{axes}]/f32:']
    lines.extend(f'    assert A{i} == {n}' for i,n in enumerate(shape))
    lines.extend([f'    assert N == {prod(shape)}', '    assert E == 128', '    assert L == 4',
                  '    flat: [N]/f32 = reshape(x)', '    bits: [N]/i32 = transmute(flat)'])

    def step(name, dtype, reads, *exprs):
        lines.append(f'    {name}: [N]/{dtype} = tk.Elementwise(')
        lines.extend(f'        %{i} = read({value})' for i, value in enumerate(reads))
        lines.extend(f'        %{i} = ve.exec({expr})' for i, expr in enumerate(exprs, len(reads)))
        lines.extend([f'        write.to([N]/{dtype})', '    )'])

    step('exp_index', 'i32', ['bits'], '%0 >>> i23', '%1 &_i i255', '%2 -_fxp i127')
    step('safe_low', 'i32', ['exp_index'], 'if %0 < i0 { i0 } else { %0 }')
    step('safe_index', 'i32', ['safe_low'], '%0 &_i i127')
    lines.append(f'    constants: [E,L]/i32 = vector([{vector}])')
    lines.append('    fixed: [N,L]/i32 = gather(constants, safe_index, E)')
    for n in range(4):
        lines.append(f'    limb{n}: [N]/i32 = slice(fixed, L, {n})')
    step('low_m', 'i32', ['bits'], f'%0 &_i i{_MASK}')
    step('high_m', 'i32', ['bits'], '%0 >>> i12', '%1 &_i i2047', '%2 |_i i2048')

    # Carry a base-4096 product modulo 2**48. Column sums fit signed int32.
    previous = None
    for n in range(4):
        step(f'low{n}', 'i32', ['low_m', f'limb{n}'], '%0 *_i %1')
        column = f'low{n}'
        if n:
            step(f'high{n}', 'i32', ['high_m', f'limb{n-1}'], '%0 *_i %1')
            step(f'partial{n}', 'i32', [column, f'high{n}'], '%0 +_fxp %1')
            step(f'column{n}', 'i32', [f'partial{n}', previous], '%0 +_fxp %1')
            column = f'column{n}'
        if n < 3:
            previous = f'carry{n}'
            step(previous, 'i32', [column], '%0 >>> i12')
        if n >= 2:
            step(f'digit{n}', 'i32', [column], f'%0 &_i i{_MASK}')

    # Compute the centered phase directly to avoid cancellation near 2*pi.
    step('upper_fixed', 'i32', ['digit3', 'digit2'], '%0 << i12', '%2 |_i %1')
    step('centered', 'i32', ['upper_fixed'], 'if %0 >= i8388608 { %0 -_fxp i16777216 } else { %0 }')
    step('integer_phase', 'i32', ['centered', 'bits'], 'if %1 < i0 { i0 -_fxp %0 } else { %0 }')
    step('float_phase', 'f32', ['integer_phase'], '%0 to_f31')
    step('raw_phase', 'f32', ['float_phase'], '%0 * f0.0000003745070282923929')
    lines.append('    phase_bits: [N]/i32 = transmute(raw_phase)')
    step('chosen', 'i32', ['bits', 'phase_bits', 'exp_index'], 'if %2 < i0 { %0 } else { %1 }')
    lines.append('    phase: [N]/f32 = transmute(chosen)')
    step('value', 'f32', ['phase'], f"{attrs['operation']} %0")
    lines.append('    value_bits: [N]/i32 = transmute(value)')
    step('nonfinite', 'i32', ['value_bits', 'exp_index'], 'if %1 == i128 { i2143289344 } else { %0 }')
    # The SDK vector sine flushes subnormals. For this exponent the correctly
    # rounded result is exactly x for sine, and exactly 1 for cosine.
    if attrs['operation']=='sin':
        step('output_bits', 'i32', ['nonfinite', 'bits', 'exp_index'], 'if %2 == i-127 { %1 } else { %0 }')
    else:
        step('output_bits', 'i32', ['nonfinite', 'exp_index'], 'if %1 == i-127 { i1065353216 } else { %0 }')
    lines.extend(['    numeric: [N]/f32 = transmute(output_bits)',
                  f'    y: [{axes}]/f32 = reshape(numeric)', '    return y'])
    return '\n'.join(lines) + '\n'


def compile_fp32_trig(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    shape = trig_geometry(specs, attrs)
    source = build_fp32_trig(specs, attrs)
    contract = {
        'inputs': [dict(specs[0], name='x', kind='user_input', user_index=0)],
        'outputs': [{'name': 'y', 'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'float32'}],
        'source_identity': {'kind': 'fp32-fixed-point-trig', 'operation': attrs['operation']},
        'tcl_rule': 'fp32_phase_reduction_48bit_v1',
        'numerical_contract': {'atol': 3e-6, 'rtol': 3e-6, 'inference_only': True},
    }
    return compile_source(source, contract, artifact_root=artifact_root).contract
