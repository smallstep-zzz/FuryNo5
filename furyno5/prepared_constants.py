"""Bounded numeric constants prepared by public TCL, never runtime host casts."""
from dataclasses import dataclass
from itertools import groupby
from math import copysign, isfinite, prod
import struct

from .tcl_layout import _strides

_DTYPES = {'bfloat16': ('bf16', 2), 'float32': ('f32', 4),
           'int32': ('i32', 4), 'int64': ('i64', 8), 'bool': ('bool', 1)}
METADATA_FULL_TARGETS = frozenset('aten.' + name + '.default' for name in (
    'zeros', 'ones', 'full', 'new_zeros', 'new_ones', 'new_full',
    'zeros_like', 'ones_like', 'full_like')) | {'aten.fill.Scalar'}
_MAX_LITERAL_RUNS = 256


@dataclass(frozen=True)
class PreparedConstantProgram:
    dsl: str
    shape: tuple
    dtype: str


def causal_bias_request(node, values, provenance):
    """Accept the literal additive bias only for an independently proved mask."""
    import torch
    from .attention_mask import is_causal_keep_mask

    if (node.target is not torch.ops.aten.where.Scalar or len(node.args) != 3
            or node.kwargs or node.args[1:] != (0.0, float('-inf'))
            or type(node.args[1]) not in (int, float) or copysign(1.0, node.args[1]) < 0
            or not isinstance(node.args[0], torch.fx.Node)):
        return None
    name = node.args[0].name
    value = values.get(name)
    result = node.meta.get('val')
    if (value is None or value.ndim not in (2, 4) or provenance[name]['buffer_dependencies']
            or not isinstance(result, torch.Tensor) or result.dtype != torch.float32
            or result.device.type != 'cpu' or not result.is_contiguous()
            or result.shape != value.shape or not is_causal_keep_mask(value, *value.shape[-2:])):
        return None
    return {'mode': 'causal_bias', 'shape': list(value.shape), 'dtype': 'float32'}


def _causal_bias(attrs):
    from .attention_mask import causal_template

    shape = attrs.get('shape')
    if (set(attrs) != {'mode', 'shape', 'dtype'} or attrs['dtype'] != 'float32'
            or not isinstance(shape, (list, tuple)) or len(shape) not in (2, 4)
            or len(shape) == 4 and tuple(shape[:2]) != (1, 1)
            or any(type(n) is not int or not 0 < n <= 1024 for n in shape)
            or prod(shape) > 16384):
        raise ValueError('causal bias requires a bounded static FP32 [Q,K] or [1,1,Q,K]')
    q, k = shape[-2:]
    axes = {'Q': q, 'K': k}
    lines = causal_template(q, k, axes)
    if len(shape) == 4:
        axes.update(B=1, H=1)
    typed = '[B, H, Q, K]/f32' if len(shape) == 4 else '[Q, K]/f32'
    bindings = ', '.join(f'{a}={n}' for a, n in axes.items())
    parameters = ', '.join(f'{a}: Axis' for a in axes)
    source = f'def prepared_constant<{bindings}>({parameters}) -> {typed}:\n'
    source += ''.join(f'    assert {a} == {n}\n' for a, n in axes.items())
    source += '\n'.join(lines) + '\n'
    source += f'''    zero: [Q, K]/f32 = full(0.0)
    bias: [Q, K]/f32 = tk.Elementwise(
        %0 = read(zero)
        %1 = read(causal)
        %2 = ve.exec(if %1 != i0 {{ %0 }} else {{ f-inf }})
        write.to([Q, K]/f32)
    )
    y: {typed} = reshape(bias)
    return y
'''
    return PreparedConstantProgram(source, tuple(shape), 'float32')


def metadata_full_request(node):
    """Prove a uniform constructor from frozen metadata, without reading values."""
    import torch
    factories = {getattr(torch.ops.aten, name).default: name for name in
                 ('zeros', 'ones', 'full', 'new_zeros', 'new_ones', 'new_full',
                  'zeros_like', 'ones_like', 'full_like')}
    if node.op != 'call_function' or node.target not in factories and node.target != torch.ops.aten.fill.Scalar:
        raise ValueError('not a qualified uniform constructor')
    name = factories.get(node.target, 'fill_like')
    expected = node.meta.get('val')
    if (not isinstance(expected, torch.Tensor) or expected.layout != torch.strided
            or expected.device.type != 'cpu' or expected.requires_grad
            or str(expected.dtype).removeprefix('torch.') not in _DTYPES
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
    value = (take('value') if name == 'fill_like' else take('fill_value') if 'full' in name
             else (1 if 'ones' in name else 0))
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
    if dtype == torch.bool:
        if type(value) not in (int, float, bool):
            raise ValueError('boolean fill needs a static scalar')
        value = bool(value)
    elif dtype_name in ('bfloat16', 'float32'):
        if type(value) not in (int, float) or not isfinite(value):
            raise ValueError('floating fill needs a finite static scalar')
        value = torch.scalar_tensor(value, dtype=dtype, device='cpu').item()
    _scalar(value, dtype_name)
    attrs = {'mode': 'full', 'shape': list(shape), 'dtype': dtype_name, 'value': value}
    build_prepared_constant([], attrs)
    return attrs


def metadata_only_zero_slices(graph, prepared):
    """Find slice values whose only uses become inputless zeros_like kernels."""
    import torch
    from .graph_layout import _operation
    from .static_slices import normalize_slice

    aten = torch.ops.aten
    zero_factories = {node for node in prepared if node.target is aten.zeros_like.default}
    if not zero_factories:
        return set()
    consumed = set()
    for node in reversed(tuple(graph.nodes)):
        if (node.op != 'call_function' or node.target is not aten.slice.Tensor
                or not node.users or any(user not in zero_factories and user not in consumed for user in node.users)):
            continue
        try:
            operation = _operation(node, torch)
            source = node.args[0].meta.get('val')
            result = node.meta.get('val')
            axis = operation['dim']
            if (not isinstance(source, torch.Tensor) or not isinstance(result, torch.Tensor)
                    or source.layout != torch.strided or result.layout != torch.strided
                    or source.device.type != 'cpu' or result.device != source.device
                    or source.dtype != result.dtype or source.requires_grad or result.requires_grad
                    or any(type(size) is not int or size <= 0 for size in (*source.shape, *result.shape))
                    or not -source.ndim <= axis < source.ndim):
                continue
            axis %= source.ndim
            span = normalize_slice(source.shape[axis], operation['start'], operation['end'], operation['step'])
            shape = list(source.shape)
            shape[axis] = span.count
        except (ValueError, TypeError, KeyError):
            continue
        if tuple(result.shape) == tuple(shape):
            consumed.add(node)
    return consumed


def canonical_constant(value, *, allow_literal=False):
    """Describe an exact prepared value, optionally using a bounded FP32 table.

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
        try:build_prepared_constant([], result)
        except ValueError:pass
        else:
            expected = torch.arange(start, start + value.numel(), dtype=torch.float32)
            if torch.equal(flat.view(torch.int32), expected.view(torch.int32)):
                return result
    if dtype in ('float32', 'int32'):
        start = flat[0].item()
        if type(start) is int or start.is_integer():
            for axis, width in enumerate(value.shape):
                if width < 2:continue
                result = attrs | {'mode': 'axis_iota', 'axis': axis, 'start': int(start)}
                try:build_prepared_constant([], result)
                except ValueError:continue
                shape = [width if i == axis else 1 for i in range(value.ndim)]
                expected = torch.arange(int(start), int(start)+width, dtype=value.dtype).reshape(shape).expand(value.shape)
                if torch.equal(raw.reshape(-1), expected.contiguous().reshape(-1).view(torch.uint8)):
                    return result
    if allow_literal and dtype == 'float32' and value.ndim:
        bits = value.view(torch.int32)
        for axis in (*range(value.ndim), None):
            if axis is None:
                vector = bits.reshape(-1)
            else:
                if value.shape[axis] == 1:
                    continue
                index = tuple(slice(None) if i == axis else 0 for i in range(value.ndim))
                vector = bits[index].contiguous()
                shape = [value.shape[axis] if i == axis else 1 for i in range(value.ndim)]
                if not torch.equal(bits, vector.reshape(shape).expand(value.shape)):
                    continue
            runs = _literal_runs(vector)
            if runs is not None:
                result = attrs | {'mode': 'literal', 'axis': axis, 'runs': runs}
                build_prepared_constant([], result)
                return result
        if bits.ndim >= 2 and 2 <= bits.shape[-1] <= 8:
            planes = []
            for plane in bits.unbind(-1):
                for axis, width in enumerate(plane.shape):
                    index = tuple(slice(None) if i == axis else 0 for i in range(plane.ndim))
                    vector = plane[index].contiguous()
                    view = [width if i == axis else 1 for i in range(plane.ndim)]
                    if torch.equal(plane, vector.reshape(view).expand(plane.shape)):
                        runs = _literal_runs(vector)
                        if runs is not None:
                            planes.append({'axis': axis, 'runs': runs})
                            break
                else:
                    break
            if len(planes) == bits.shape[-1] and sum(len(p['runs']) for p in planes) <= _MAX_LITERAL_RUNS:
                result = attrs | {'mode': 'coordinate_table', 'planes': planes}
                build_prepared_constant([], result)
                return result
    raise ValueError('prepared constants require bit-exact uniform, flat iota, or broadcast axis iota values')


def _literal_runs(vector):
    runs = []
    for word, items in groupby(vector.tolist()):
        length = sum(1 for _ in items)
        number = struct.unpack('!f', struct.pack('!i', word))[0]
        runs.append([length, number])
        if len(runs) > _MAX_LITERAL_RUNS:
            return None
    return runs


def _scalar(value, dtype):
    if dtype == 'bool':
        if type(value) is not bool:
            raise ValueError('prepared boolean requires a boolean literal')
        return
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
    if isinstance(attrs, dict) and attrs.get('mode') == 'causal_bias':
        return _causal_bias(attrs)
    if isinstance(attrs, dict) and attrs.get('mode') == 'literal':
        return _literal_table(attrs)
    if isinstance(attrs, dict) and attrs.get('mode') == 'coordinate_table':
        return _coordinate_table(attrs)
    if (not isinstance(attrs, dict) or not isinstance(attrs.get('dtype'), str)
            or attrs['dtype'] not in _DTYPES
            or attrs.get('mode') not in ('full', 'iota', 'axis_iota')):
        raise ValueError('prepared constant needs an explicit numeric dtype and full/iota/axis_iota mode')
    mode, dtype = attrs['mode'], attrs['dtype']
    keys = {'shape', 'dtype', 'mode', 'value' if mode == 'full' else 'start'}
    if mode == 'axis_iota':keys.add('axis')
    if set(attrs) != keys:
        raise ValueError('unqualified prepared constant attributes')
    shape = attrs['shape']
    if (not isinstance(shape, (list, tuple)) or len(shape) > 5
            or any(type(n) is not int or n <= 0 for n in shape)
            or prod(shape) * _DTYPES[dtype][1] > (16 << 20 if mode == 'full' else 64 << 10)):
        raise ValueError('prepared constant requires positive static rank 0..5 within the full/iota output budget')
    shape = tuple(shape)
    if mode == 'iota' and (not shape or dtype not in ('int32', 'int64', 'float32')):
        raise ValueError('prepared iota requires a nonscalar int32/int64/FP32 tensor')
    if mode == 'axis_iota' and (not shape or dtype not in ('float32', 'int32')
            or type(attrs['axis']) is not int or not 0 <= attrs['axis'] < len(shape)):
        raise ValueError('axis iota needs a nonnegative static axis and FP32/int32 output')
    width = shape[attrs['axis']] if mode == 'axis_iota' else prod(shape)
    if mode in ('iota', 'axis_iota') and dtype == 'float32':
        start = attrs['start']
        if type(start) is not int or not -(1 << 24) <= start < start + width <= 1 << 24:
            raise ValueError('prepared FP32 iota start/stop must be exact int32 integers within [-2^24, 2^24]')
    _scalar(attrs['value' if mode == 'full' else 'start'], dtype)
    if mode == 'iota':
        _scalar(attrs['start'] + prod(shape) - 1, dtype)
    if mode == 'axis_iota':_scalar(attrs['start'] + width, 'int32')
    axes = [f'A{i}' for i in range(len(shape))]
    sizes = dict(zip(axes, shape))

    def typed(names):
        return '[' + ', '.join(names) + ']/' + _DTYPES[dtype][0]

    if mode == 'full' and dtype == 'bool':
        storage = axes or ['One']
        if not axes:
            sizes['One'] = 1
        geometry = '[' + ', '.join(storage) + ']'
        encoded = 'y' if axes else 'encoded'
        lines = [f'    raw: {geometry}/i8 = full({int(attrs["value"])})',
                 f'    {encoded}: {geometry}/bool = transmute(raw)']
        if not axes:
            lines.append(f'    y: {typed(axes)} = reshape(encoded)')
    elif mode == 'full':
        if axes:
            lines = [f'    y: {typed(axes)} = full({attrs["value"]!r})']
        else:
            # Direct rank-zero full is rejected by tcc2026.4; this public route compiles.
            sizes['One'] = 1
            lines = [f'    x: {typed(["One"])} = full({attrs["value"]!r})',
                     f'    y: {typed([])} = reshape(x)']
    elif mode == 'axis_iota':
        axis = axes[attrs['axis']]
        lines = [f'    x: [{axis}]/i32 = arange(start={attrs["start"]}, {attrs["start"] + width})']
        value = 'x'
        if dtype == 'float32':
            lines += [f'    converted: [{axis}]/f32 = tk.Elementwise(',
                      '        %0 = read(x)', '        %1 = ve.exec(%0 to_f31)',
                      f'        write.to([{axis}]/f32)', '    )']
            value = 'converted'
        lines += [f'    y: {typed(axes)} = tk.TensorOperation(',
                  f'        %0 = read({value}, broadcast_to=[{", ".join(axes)}])',
                  f'        write.to({typed(axes)})', '    )']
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


def _literal_table(attrs):
    if set(attrs) != {'mode', 'shape', 'dtype', 'axis', 'runs'} or attrs['dtype'] != 'float32':
        raise ValueError('literal table requires exact FP32 shape, axis and runs')
    shape, axis, runs = attrs['shape'], attrs['axis'], attrs['runs']
    if (not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= 5
            or any(type(n) is not int or n <= 0 for n in shape) or prod(shape) * 4 > 64 << 10
            or axis is not None and (type(axis) is not int or not 0 <= axis < len(shape))
            or not isinstance(runs, (list, tuple)) or not 1 <= len(runs) <= _MAX_LITERAL_RUNS):
        raise ValueError('literal table exceeds the static shape or run budget')
    width = prod(shape) if axis is None else shape[axis]
    axes = [f'A{i}' for i in range(len(shape))]
    flat = (axes[0] if len(axes) == 1 else 'Flat') if axis is None else axes[axis]
    sizes = dict(zip(axes, shape))
    sizes[flat] = width
    lines, expression = _emit_runs(runs, width, sizes, '')
    lines.append(f'    table: [{flat}]/f32 = {expression}')
    geometry = '[' + ', '.join(axes) + ']'
    if axis is None:
        lines.append(f'    y: {geometry}/f32 = reshape(table)')
    else:
        lines.extend((f'    y: {geometry}/f32 = tk.TensorOperation(',
                      f'        %0 = read(table, broadcast_to={geometry})',
                      f'        write.to({geometry}/f32)', '    )'))
    return _table_program(shape, geometry, sizes, lines)


def _emit_runs(runs, width, sizes, prefix):
    parts, lines, total = [], [], 0
    for i, run in enumerate(runs):
        if (not isinstance(run, (list, tuple)) or len(run) != 2
                or type(run[0]) is not int or not 1 <= run[0] <= width):
            raise ValueError('literal table run requires a positive bounded length')
        count, value = run
        _scalar(value, 'float32')
        run_axis, part = f'Len{prefix}{i}', f'part{prefix}{i}'
        sizes[run_axis] = count
        lines.append(f'    {part}: [{run_axis}]/f32 = full({float(value)!r})')
        parts.append(part)
        total += count
    if total != width:
        raise ValueError('literal table runs do not match the declared width')
    expression = f'reshape({parts[0]})' if len(parts) == 1 else 'concat([' + ', '.join(parts) + '])'
    return lines, expression


def _coordinate_table(attrs):
    if set(attrs) != {'mode', 'shape', 'dtype', 'planes'} or attrs['dtype'] != 'float32':
        raise ValueError('coordinate table requires an explicit FP32 shape and planes')
    shape, planes = attrs['shape'], attrs['planes']
    if (not isinstance(shape, (list, tuple)) or not 2 <= len(shape) <= 5
            or any(type(n) is not int or n <= 0 for n in shape) or prod(shape) * 4 > 64 << 10
            or not 2 <= shape[-1] <= 8 or not isinstance(planes, (list, tuple)) or len(planes) != shape[-1]):
        raise ValueError('coordinate table exceeds the static shape or plane budget')
    axes = [f'A{i}' for i in range(len(shape))]
    sizes = dict(zip(axes, shape))
    sizes['Prefix'] = prod(shape[:-1])
    geometry = '[' + ', '.join(axes) + ']'
    plane_geometry = '[' + ', '.join(axes[:-1]) + ']'
    lines, columns, count = [], [], 0
    for i, plane in enumerate(planes):
        if not isinstance(plane, dict) or set(plane) != {'axis', 'runs'}:
            raise ValueError('coordinate table needs an explicit axis and runs per plane')
        axis, runs = plane['axis'], plane['runs']
        if (type(axis) is not int or not 0 <= axis < len(shape)-1
                or not isinstance(runs, (list, tuple)) or not 1 <= len(runs) <= _MAX_LITERAL_RUNS-count):
            raise ValueError('coordinate table exceeds the run budget or has an invalid axis')
        count += len(runs)
        definitions, expression = _emit_runs(runs, shape[axis], sizes, f'{i}_')
        column = f'Column{i}'
        sizes[column] = 1
        lines.extend(definitions)
        lines.extend((f'    vector{i}: [{axes[axis]}]/f32 = {expression}',
                      f'    plane{i}: {plane_geometry}/f32 = tk.TensorOperation(',
                      f'        %0 = read(vector{i}, broadcast_to={plane_geometry})',
                      f'        write.to({plane_geometry}/f32)', '    )',
                      f'    col{i}: [Prefix, {column}]/f32 = reshape(plane{i})'))
        columns.append(f'col{i}')
    packed = f'[Prefix, {axes[-1]}]/f32'
    lines += [f'    joined: {packed} = concat([{", ".join(columns)}])',
              f'    copied: {packed} = tk.TensorOperation(',
              '        %0 = read(joined)', f'        write.to({packed})', '    )',
              f'    y: {geometry}/f32 = reshape(copied)']
    return _table_program(shape, geometry, sizes, lines)


def _table_program(shape, geometry, sizes, lines):
    template = ', '.join(f'{name}={size}' for name, size in sizes.items())
    parameters = ', '.join(f'{name}: Axis' for name in sizes)
    source = f'def prepared_constant<{template}>({parameters}) -> {geometry}/f32:\n'
    source += ''.join(f'    assert {name} == {size}\n' for name, size in sizes.items())
    source += '\n'.join(lines) + '\n    return y\n'
    return PreparedConstantProgram(source, tuple(shape), 'float32')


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
