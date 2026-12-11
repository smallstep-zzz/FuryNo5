"""Static dense constant padding through public TCL full/concat operations.

This is a value-producing region. Strided inputs require an explicit packing
region; negative padding and nonconstant modes have separate contracts.
"""
from dataclasses import dataclass
from math import isfinite, prod
import struct

from .tcl_layout import _strides


TARGETS = {'aten.pad.default': 'constant_padding',
           'aten.constant_pad_nd.default': 'constant_padding'}
DTYPES = {'bfloat16': 'bf16', 'float32': 'f32'}


@dataclass(frozen=True)
class PaddingProgram:
    dsl: str
    shape: tuple
    dtype: str


def _padding(value, rank=None):
    if (not isinstance(value, (list, tuple)) or len(value) % 2
            or (rank is not None and len(value) > 2 * rank)
            or any(type(n) is not int or n < 0 for n in value)):
        raise ValueError('padding needs an even static list of nonnegative integer widths within the input rank')
    return tuple(value)


def _literal(value, dtype):
    if type(value) not in (int, float):
        raise ValueError('constant padding value must be a static real scalar')
    try:
        value = float(value)
        packed = struct.pack('!f', value)
    except (OverflowError, struct.error):
        raise ValueError('constant padding value must be exactly representable in the output dtype') from None
    if (not isfinite(value) or struct.unpack('!f', packed)[0] != value
            or dtype == 'bfloat16' and int.from_bytes(packed, 'big') & 0xffff):
        raise ValueError('constant padding value must be finite and exactly representable in the output dtype')
    return value


def padding_request(node):
    """Canonicalize equivalent ATen constant-padding overloads, without tensor work."""
    target = str(node.target)
    if target not in TARGETS or not 1 <= len(node.args) <= (4 if target == 'aten.pad.default' else 3):
        raise ValueError('unsupported constant-padding overload/arity')
    keys = ('pad', 'mode', 'value') if target == 'aten.pad.default' else ('pad', 'value')
    positional = dict(zip(keys, node.args[1:]))
    attrs = dict(node.kwargs)
    if set(attrs) - set(keys) or set(attrs) & set(positional):
        raise ValueError('unknown or duplicate constant-padding attributes')
    attrs = positional | attrs
    mode = attrs.pop('mode', 'constant')
    # Zero widths copy the input in every mode, e.g. Swin2SR's reflect pad of an aligned image.
    zero = isinstance(attrs.get('pad'), (list, tuple)) and all(type(n) is int and n == 0 for n in attrs['pad'])
    if 'pad' not in attrs or mode != 'constant' and not zero:
        raise ValueError('only explicit static constant padding is qualified')
    padding = _padding(attrs['pad'])
    value = attrs.get('value', 0.)
    if value is None and target == 'aten.pad.default':
        value = 0.
    if type(value) not in (int, float):
        raise ValueError('constant padding value must be a static real scalar')
    return [node.args[0]], {'padding': list(padding), 'value': value}


def build_padding(specs, attrs):
    if (not isinstance(specs, (list, tuple)) or len(specs) != 1 or not isinstance(specs[0], dict)
            or not isinstance(attrs, dict) or set(attrs) - {'padding', 'value'} or 'padding' not in attrs):
        raise ValueError('constant padding requires one tensor and qualified padding/value attributes')
    spec = specs[0]
    shape, stride, dtype = spec.get('shape'), spec.get('stride'), spec.get('dtype')
    if (not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= 5
            or any(type(n) is not int or n < 1 for n in shape)
            or type(dtype) is not str or dtype not in DTYPES):
        raise ValueError('constant padding needs a positive static rank 1..5 BF16/FP32 tensor; no implicit casts')
    shape = tuple(shape)
    if (not isinstance(stride, (list, tuple)) or len(stride) != len(shape)
            or any(type(n) is not int or n < 0 for n in stride)
            or any(size != 1 and actual != expected for size, actual, expected in zip(shape, stride, _strides(shape)))):
        raise ValueError('constant padding requires a dense input; pack strided views explicitly')
    padding = _padding(attrs['padding'], len(shape))
    value = _literal(attrs.get('value', 0.), dtype)
    sizes = {f'A{i}': n for i, n in enumerate(shape)}
    input_axes = list(sizes)
    axes = list(input_axes)
    current = list(shape)
    lines = []
    source_value = 'p0'
    working_elements = prod(shape)
    typed = lambda dims: '[' + ', '.join(dims) + ']/' + DTYPES[dtype]
    steps = 0
    for pair in range(len(padding) // 2):
        left, right = padding[2*pair:2*pair+2]
        if not left and not right:
            continue
        dim = len(shape) - pair - 1
        prefix, suffix, output = f'P{pair}', f'S{pair}', f'O{pair}'
        sizes.update({prefix: prod(current[:dim]), suffix: prod(current[dim+1:]),
                      output: current[dim] + left + right})
        lines.append(f'    v{pair}: {typed([prefix, axes[dim], suffix])} = reshape({source_value})')
        pieces = []
        for side, width in (('left', left), ('right', right)):
            if not width:
                continue
            width_axis = f'{side.upper()}{pair}'
            sizes[width_axis] = width
            lines.append(f'    {side}{pair}: {typed([prefix, width_axis, suffix])} = full({value!r})')
            pieces.append(f'{side}{pair}')
        pieces.insert(int(bool(left)), f'v{pair}')
        packed = typed([prefix, output, suffix])
        lines.append(f'    joined{pair}: {packed} = concat([{", ".join(pieces)}])')
        lines.append(f'    copied{pair}: {packed} = tk.TensorOperation(\n'
                     f'        %0 = read(joined{pair})\n        write.to({packed})\n    )')
        working_elements += (left + right) * sizes[prefix] * sizes[suffix]
        current[dim] += left + right
        working_elements += 2 * prod(current)
        axes[dim] = output
        source_value = f'step{pair}'
        lines.append(f'    {source_value}: {typed(axes)} = reshape(copied{pair})')
        steps += 1
    if not steps:
        working_elements += prod(shape)
        lines.append(f'    copied: {typed(axes)} = tk.TensorOperation(\n'
                     f'        %0 = read(p0)\n        write.to({typed(axes)})\n    )')
        source_value = 'copied'
    if working_elements * {'bfloat16': 2, 'float32': 4}[dtype] > 128 << 20:
        raise ValueError('constant padding input/intermediate working-set budget exceeds 128 MiB')
    parameters = [f'    p0: {typed(input_axes)}']
    parameters += [f'    {name}: Axis' for name in sizes if name not in input_axes]
    source = 'def constant_padding<' + ', '.join(f'{name}={size}' for name, size in sizes.items()) + '>(\n'
    source += ',\n'.join(parameters) + f'\n) -> {typed(axes)}:\n'
    source += ''.join(f'    assert {name} == {size}\n' for name, size in sizes.items())
    source += '\n'.join(lines) + f'\n    y: {typed(axes)} = reshape({source_value})\n    return y\n'
    return PaddingProgram(source, tuple(current), dtype)


def compile_padding(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    program = build_padding(specs, attrs)
    base = {'inputs': [dict(specs[0], name='p0', kind='user_input', user_index=0)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': list(_strides(program.shape))}],
            'source_identity': {'kind': 'public-constant-padding-family',
                                'padding': list(attrs['padding']), 'value': float(attrs.get('value', 0.))},
            'tcl_rule': 'dense_constant_padding_packed_v1'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
