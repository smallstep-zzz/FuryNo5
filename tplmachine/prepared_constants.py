"""Bounded numeric constants prepared by public TCL, never runtime host casts."""
from dataclasses import dataclass
from math import copysign, isfinite, prod
import struct

from .tcl_layout import _strides

_DTYPES = {'bfloat16': ('bf16', 2), 'float32': ('f32', 4),
           'int32': ('i32', 4), 'int64': ('i64', 8)}
METADATA_FULL_TARGETS = frozenset('aten.' + name + '.default' for name in (
    'zeros', 'ones', 'full', 'new_zeros', 'new_ones', 'new_full',
    'zeros_like', 'ones_like', 'full_like'))


@dataclass(frozen=True)
class PreparedConstantProgram:
    dsl: str
    shape: tuple
    dtype: str


def metadata_full_request(node):
    """Prove a uniform constructor from frozen metadata, without reading values."""
    import torch
    factories = {getattr(torch.ops.aten, name).default: name for name in
                 ('zeros', 'ones', 'full', 'new_zeros', 'new_ones', 'new_full',
                  'zeros_like', 'ones_like', 'full_like')}
    if node.op != 'call_function' or node.target not in factories:
        raise ValueError('not a qualified uniform constructor')
    name = factories[node.target]
    expected = node.meta.get('val')
    if (not isinstance(expected, torch.Tensor) or expected.layout != torch.strided
            or expected.device.type != 'cpu' or expected.requires_grad
            or expected.dtype not in (torch.bfloat16, torch.float32)
            or not expected.is_contiguous() or expected.is_conj() or expected.is_neg()
            or expected.ndim > 5 or any(type(n) is not int or n <= 0 for n in expected.shape)):
        raise ValueError('uniform constructor needs frozen dense CPU BF16/FP32 metadata')
    arguments = list(node.args)
    options = dict(node.kwargs)

    def take(key):
        if arguments:
            if key in options:raise ValueError('duplicate constructor argument')
            return arguments.pop(0)
        if key not in options:raise ValueError('missing constructor argument')
        return options.pop(key)

    reference = None
    if name.startswith('new_') or name.endswith('_like'):
        source = take('self')
        reference = source.meta.get('val') if isinstance(source, torch.fx.Node) else None
        if (not isinstance(reference, torch.Tensor) or reference.layout != torch.strided
                or reference.device.type != 'cpu' or reference.requires_grad
                or any(type(n) is not int or n < 0 for n in reference.shape)):
            raise ValueError('uniform constructor reference must have frozen CPU metadata')
    shape = tuple(reference.shape) if name.endswith('_like') else take('size')
    if (not isinstance(shape, (list, tuple)) or any(type(n) is not int or n <= 0 for n in shape)
            or tuple(shape) != tuple(expected.shape)):
        raise ValueError('constructor size differs from frozen output metadata')
    value = take('fill_value') if 'full' in name else (1 if 'ones' in name else 0)
    allowed = {'dtype', 'layout', 'device', 'pin_memory'}
    if name.endswith('_like'):allowed.add('memory_format')
    pin, layout, memory = (options.get(key) for key in ('pin_memory', 'layout', 'memory_format'))
    declared_dtype = options.get('dtype')
    if (arguments or set(options) - allowed or (pin is not None and pin is not False)
            or (layout is not None and layout is not torch.strided)
            or (memory is not None and memory is not torch.preserve_format and memory is not torch.contiguous_format)
            or (declared_dtype is not None and not isinstance(declared_dtype, torch.dtype))):
        raise ValueError('unqualified uniform constructor options')
    inferred = reference.dtype if reference is not None else (
        torch.int64 if name == 'full' and type(value) is int else torch.get_default_dtype())
    dtype = inferred if declared_dtype is None else declared_dtype
    if dtype != expected.dtype:
        raise ValueError('constructor dtype differs from frozen output metadata')
    device = options.get('device')
    if device is None:device = reference.device if reference is not None else torch.get_default_device()
    if not isinstance(device, (str, torch.device)):
        raise ValueError('uniform constructor requires a literal CPU device')
    try:device = torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise ValueError('uniform constructor requires a literal CPU device') from exc
    if device.type != 'cpu':raise ValueError('uniform constructor requires a literal CPU device')
    dtype_name = str(dtype).removeprefix('torch.')
    _scalar(value, dtype_name)
    attrs = {'mode': 'full', 'shape': list(shape), 'dtype': dtype_name, 'value': float(value)}
    build_prepared_constant([], attrs)
    return attrs


def canonical_constant(value):
    """Describe a frozen CPU tensor as an exact full or integer-valued unit arange.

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
    if dtype == 'float32' and flat[0].item().is_integer():
        start = int(flat[0].item())
        result = attrs | {'mode': 'iota', 'start': start}
        build_prepared_constant([], result)
        expected = torch.arange(start, start + value.numel(), dtype=torch.float32)
        if torch.equal(flat.view(torch.int32), expected.view(torch.int32)):
            return result
    raise ValueError('prepared constants support only bit-exact uniform values or exact integer-valued unit arange')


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
    """Build inputless full values up to 16 MiB, or bounded 64 KiB iota values."""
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
            or prod(shape) * _DTYPES[dtype][1] > (16 << 20 if mode == 'full' else 64 << 10)):
        raise ValueError('prepared constant requires positive static rank 0..5 within the full/iota output budget')
    shape = tuple(shape)
    if mode == 'iota' and (not shape or dtype not in ('int32', 'int64', 'float32')):
        raise ValueError('prepared iota requires a nonscalar int32/int64/FP32 tensor')
    if mode == 'iota' and dtype == 'float32':
        start = attrs['start']
        if type(start) is not int or not -(1 << 24) <= start < start + prod(shape) <= 1 << 24:
            raise ValueError('prepared FP32 iota start/stop must be exact int32 integers within [-2^24, 2^24]')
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
        if dtype == 'float32':
            lines = [f'    x: [{flat}]/i32 = arange(start={attrs["start"]}, {attrs["start"] + prod(shape)})',
                     f'    converted: [{flat}]/f32 = tk.Elementwise(',
                     '        %0 = read(x)', '        %1 = ve.exec(%0 to_f31)',
                     f'        write.to([{flat}]/f32)', '    )',
                     f'    y: {typed(axes)} = reshape(converted)']
        else:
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
