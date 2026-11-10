"""Small numeric constants prepared by public TCL, never runtime host casts."""
from dataclasses import dataclass
from math import copysign, isfinite, prod
import struct

from .tcl_layout import _strides

_DTYPES = {'bfloat16': ('bf16', 2), 'float32': ('f32', 4),
           'int32': ('i32', 4), 'int64': ('i64', 8)}


@dataclass(frozen=True)
class PreparedConstantProgram:
    dsl: str
    shape: tuple
    dtype: str


def canonical_constant(value):
    """Describe a frozen CPU tensor as an exact full or integer unit arange.

    No tensor is cast. Unsupported values raise ``ValueError`` so the caller
    keeps the original graph boundary. Mixed signed floating zeros are distinct.
    """
    import torch
    dtype = str(getattr(value, 'dtype', '')).removeprefix('torch.')
    if (type(value) is not torch.Tensor or value.device.type != 'cpu'
            or value.layout != torch.strided or value.requires_grad or value.is_conj()
            or value.is_neg() or dtype not in _DTYPES or not value.is_contiguous()
            or value.ndim > 5 or any(type(n) is not int or n <= 0 for n in value.shape)
            or not 0 < value.numel() * value.element_size() <= 64 << 10
            or not torch.isfinite(value).all().item()):
        raise ValueError('prepared constants require frozen dense CPU BF16/FP32/int32/int64 values up to 64 KiB')
    flat = value.reshape(-1)
    attrs = {'shape': list(value.shape), 'dtype': dtype}
    raw = flat.view(torch.uint8).reshape(value.numel(), value.element_size())
    if torch.all(raw == raw[0]).item():
        result = attrs | {'mode': 'full', 'value': flat[0].item()}
        build_prepared_constant([], result)
        return result
    if dtype in ('int32', 'int64'):
        start = flat[0].item()
        if flat.tolist() == list(range(start, start + value.numel())):
            result = attrs | {'mode': 'iota', 'start': start}
            build_prepared_constant([], result)
            return result
    raise ValueError('prepared constants support only bit-exact uniform values or integer unit arange')


def _scalar(value, dtype):
    if dtype in ('int32', 'int64'):
        # shortcut: qualify signed int32 values even for i64 output until larger literals have runtime evidence.
        if type(value) is not int or not -(1 << 31) <= value < 1 << 31:
            raise ValueError('prepared integer constant must fit the qualified signed int32 value range exactly')
        return
    if type(value) not in (int, float):
        raise ValueError('prepared floating constant requires a finite exact number')
    try:
        packed = struct.pack('!f', value)
        rounded = struct.unpack('!f', packed)[0]
        exact = (isfinite(rounded) and rounded == value
                 and (value != 0 or copysign(1, rounded) == copysign(1, value)))
    except (OverflowError, struct.error):
        exact = False
    if not exact or (dtype == 'bfloat16' and int.from_bytes(packed, 'big') & 0xffff):
        raise ValueError('prepared floating constant must fit its declared dtype without narrowing')


def build_prepared_constant(specs, attrs):
    """Build an inputless, dtype-preserving constant program bounded to 64 KiB."""
    if not isinstance(specs, (list, tuple)) or specs:
        raise ValueError('prepared constant has no tensor inputs')
    if (not isinstance(attrs, dict) or not isinstance(attrs.get('dtype'), str)
            or attrs['dtype'] not in _DTYPES
            or attrs.get('mode') not in ('full', 'iota')):
        raise ValueError('prepared constant needs an explicit numeric dtype and full/iota mode')
    mode, dtype = attrs['mode'], attrs['dtype']
    if set(attrs) != {'shape', 'dtype', 'mode', 'value' if mode == 'full' else 'start'}:
        raise ValueError('unqualified prepared constant attributes')
    shape = attrs['shape']
    if (not isinstance(shape, (list, tuple)) or len(shape) > 5
            or any(type(n) is not int or n <= 0 for n in shape)
            or prod(shape) * _DTYPES[dtype][1] > 64 << 10):
        raise ValueError('prepared constant requires positive static rank 0..5 dimensions up to 64 KiB')
    shape = tuple(shape)
    if mode == 'iota' and (not shape or dtype not in ('int32', 'int64')):
        raise ValueError('prepared iota requires a nonscalar int32/int64 tensor')
    _scalar(attrs['value' if mode == 'full' else 'start'], dtype)
    if mode == 'iota':
        _scalar(attrs['start'] + prod(shape) - 1, dtype)
    axes = [f'A{i}' for i in range(len(shape))]
    sizes = dict(zip(axes, shape))

    def typed(names):
        return '[' + ', '.join(names) + ']/' + _DTYPES[dtype][0]

    if mode == 'full':
        if axes:
            lines = [f'    y: {typed(axes)} = full({attrs["value"]!r})']
        else:
            # Direct rank-zero full is rejected by tcc2026.4; this public route compiles.
            sizes['One'] = 1
            lines = [f'    x: {typed(["One"])} = full({attrs["value"]!r})',
                     f'    y: {typed([])} = reshape(x)']
    else:
        flat = axes[0] if len(axes) == 1 else 'Flat'
        if flat == 'Flat':
            sizes[flat] = prod(shape)
        lines = [f'    x: {typed([flat])} = arange(start={attrs["start"]}, {attrs["start"] + prod(shape)})']
        lines.append(f'    y: {typed(axes)} = reshape(x)')
    bindings = ', '.join(f'{axis}={size}' for axis, size in sizes.items())
    parameters = ',\n'.join(f'    {axis}: Axis' for axis in sizes)
    source = f'def prepared_constant<{bindings}>(\n{parameters}\n) -> {typed(axes)}:\n'
    source += ''.join(f'    assert {axis} == {size}\n' for axis, size in sizes.items())
    source += '\n'.join(lines) + '\n    return y\n'
    return PreparedConstantProgram(source, shape, dtype)


def compile_prepared_constant(specs, attrs, *, artifact_root=None):
    """Compile constant preparation and retain its inputless EDF contract."""
    from .tcl_compiler import compile_source
    program = build_prepared_constant(specs, attrs)
    base = {'inputs': [], 'outputs': [{'name': 'y', 'shape': list(program.shape),
             'dtype': program.dtype, 'stride': list(_strides(program.shape))}],
            'source_identity': {'kind': 'public-prepared-constant', 'operation': 'prepared_constant',
                                'attributes': dict(attrs, shape=list(program.shape))},
            'tcl_rule': 'numeric_prepared_constant_v1',
            'execution_kind': 'static_value_preparation'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
