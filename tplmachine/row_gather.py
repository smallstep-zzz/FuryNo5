"""Exact row gathers with checked external int32 indices and public TCL gather."""

from dataclasses import dataclass
from math import prod

from .static_slices import normalize_slice
from .tcl_layout import _dense, _dim, _shape, _strides, emit_flat_gather


@dataclass(frozen=True)
class RowGatherProgram:
    dsl: str
    shape: tuple
    dtype: str
    output_stride: tuple


def exclusive_int32_index_source(indices, consumer):
    """Look through an exclusive int32 -> int64 widening that preserves all values."""
    import torch
    from torch.fx import Node

    if not isinstance(indices, Node) or tuple(indices.users) != (consumer,):
        return None
    aten = torch.ops.aten
    if not ((indices.target == aten.to.dtype and not indices.kwargs and len(indices.args) == 2
             and indices.args[1] == torch.int64)
            or (indices.target == aten._to_copy.default and len(indices.args) == 1
                and indices.kwargs == {'dtype': torch.int64})):
        return None
    source = indices.args[0]
    before = source.meta.get('val') if isinstance(source, Node) else None
    after = indices.meta.get('val')
    if (isinstance(before, torch.Tensor) and isinstance(after, torch.Tensor)
            and before.dtype == torch.int32 and after.dtype == torch.int64 and before.shape == after.shape):
        return source
    return None


def row_gather_index_range(spec, rows, *, clamp_zero=False, wrap_negative=False):
    """Intersect this lookup's bounds with any existing external input guard."""
    if spec.get('kind') not in ('user_input', 'parameter', 'buffer') or spec.get('dtype') != 'int32':
        raise ValueError('row gather needs an externally checked int32 index range')
    minimum = -(2**31) if clamp_zero else -rows if wrap_negative else 0
    old = spec.get('value_range', {'min': minimum, 'max_exclusive': rows})
    low, high = max(minimum, old['min']), min(rows, old['max_exclusive'])
    if low >= high:
        raise ValueError('row gather has an empty index range')
    return {'min': low, 'max_exclusive': high}


def checked_index_spec(source, spec, owned_users, rows, *, clamp_zero=False, wrap_negative=False,
                       supports_int64=False):
    """Use an i32 device input only when every original i64 use is owned by a lookup."""
    if spec['dtype'] == 'int64':
        if (not supports_int64 or spec['kind'] != 'user_input' or source.op != 'placeholder'
                or not set(source.users) <= owned_users
                or tuple(spec['stride']) != _strides(spec['shape'])):
            raise ValueError('external int64 indices require an exclusive dense input and a compatible consumer')
        spec = dict(spec, dtype='int32', index_input_dtype='int64')
    return spec | {'value_range': row_gather_index_range(spec, rows, clamp_zero=clamp_zero,
                                                        wrap_negative=wrap_negative)}


def _spec(value):
    return {'shape': tuple(value.shape), 'stride': value.stride(),
            'dtype': str(value.dtype).removeprefix('torch.')}


def _gather_arguments(node):
    import torch
    if (node.target != torch.ops.aten.gather.default or len(node.args) != 3
            or set(node.kwargs) - {'sparse_grad'} or node.kwargs.get('sparse_grad', False) is not False):
        raise ValueError('gather expects the static dense inference overload')
    table, dim, indices = node.args
    if any(not isinstance(v, torch.fx.Node) or not isinstance(v.meta.get('val'), torch.Tensor)
           or v.meta['val'].layout != torch.strided or v.meta['val'].requires_grad
           for v in (table, indices)):
        raise ValueError('gather requires static strided inference tensors')
    return table, _dim(dim, table.meta['val'].ndim), indices


def element_gather_request(node):
    table, dim, indices = _gather_arguments(node)
    source = exclusive_int32_index_source(indices, node)
    consumed = {indices} if source is not None else set()
    indices = indices if source is None else source
    index_spec = _spec(indices.meta['val'])
    if index_spec['dtype'] == 'int64':
        index_spec['dtype'] = 'int32'  # checked_index_spec proves this at the plan boundary
    attrs = {'dim': dim}
    program = build_row_gather([_spec(table.meta['val']), index_spec], attrs)
    if _spec(node.meta['val']) != {'shape': program.shape, 'stride': program.output_stride, 'dtype': program.dtype}:
        raise ValueError('gather result differs from the original ABI')
    return [table, indices], attrs, consumed


def index_select_request(node):
    """An index vector selects the same positions for every other axis."""
    import torch
    if len(node.args) != 3 or node.kwargs:
        raise ValueError('index_select needs a table, static axis and one index vector')
    table, dim, indices = node.args
    if any(not isinstance(arg, torch.fx.Node) or not isinstance(arg.meta.get('val'), torch.Tensor)
           or arg.meta['val'].layout != torch.strided or arg.meta['val'].requires_grad
           for arg in (table, indices)):
        raise ValueError('index_select requires static strided inference tensors')
    table_spec = _spec(table.meta['val'])
    dim = _dim(dim, len(table_spec['shape']))
    if dim == 0 and len(table_spec['shape']) == 2:
        raise ValueError('use the existing row-wise index_select fast path')
    source = exclusive_int32_index_source(indices, node)
    consumed = {indices} if source is not None else set()
    indices = indices if source is None else source
    index = _spec(indices.meta['val'])
    if index['dtype'] not in ('int32', 'int64'):
        raise ValueError('index_select requires integer indices')
    attrs = {'dim': dim, 'vector': True}
    program = build_row_gather([table_spec, index | {'dtype': 'int32'}], attrs)
    if _spec(node.meta['val']) != {'shape': program.shape, 'stride': program.output_stride, 'dtype': program.dtype}:
        raise ValueError('index_select result differs from the captured ABI')
    return [table, indices], attrs, consumed


def advanced_index_request(node):
    """Single tensor indexing on axis zero, including PyTorch's negative indices."""
    import torch
    if (node.target != torch.ops.aten.index.Tensor or node.kwargs or len(node.args) != 2
            or not isinstance(node.args[1], (list, tuple)) or len(node.args[1]) != 1):
        raise ValueError('advanced lookup needs one index for axis zero')
    table, (indices,) = node.args
    if any(not isinstance(arg, torch.fx.Node) or not isinstance(arg.meta.get('val'), torch.Tensor)
           or arg.meta['val'].layout != torch.strided or arg.meta['val'].requires_grad
           for arg in (table, indices)):
        raise ValueError('advanced lookup needs two static strided tensors')
    index_spec = _spec(indices.meta['val'])
    table_spec = _spec(table.meta['val'])
    if (index_spec['dtype'] not in ('int32', 'int64') or len(table_spec['shape']) != 2
            or len(index_spec['shape']) != 1):
        raise ValueError('advanced lookup needs a rank-two table and one index vector')
    attrs = {'wrap_negative': True}
    program = build_row_gather([table_spec, index_spec | {'dtype': 'int32'}], attrs)
    if _spec(node.meta['val']) != {'shape': program.shape, 'stride': program.output_stride, 'dtype': program.dtype}:
        raise ValueError('advanced lookup result differs from the captured ABI')
    return [table, indices], attrs, set()


def row_gather_request(node):
    """Prove an exclusive trailing-channel broadcast of one index per output row."""
    import torch
    from torch.fx import Node

    def tensor(value):
        meta = value.meta.get('val') if isinstance(value, Node) else None
        if not isinstance(meta, torch.Tensor) or meta.layout != torch.strided or meta.requires_grad:
            raise ValueError('row gather requires static strided inference tensors')
        _shape(meta.shape)
        return meta

    aten = torch.ops.aten
    table, dim, expanded = _gather_arguments(node)
    table_value = tensor(table)
    rank = table_value.ndim
    if rank not in (2, 3) or _dim(dim, rank) != rank - 2:
        raise ValueError('row gather must select along the penultimate table axis')
    expanded_value = tensor(expanded)
    if (expanded.target != aten.expand.default or len(expanded.args) != 2
            or expanded.kwargs or tuple(expanded.users) != (node,)):
        raise ValueError('row gather requires one exclusive index expand')
    inserted, sizes = expanded.args
    inserted_value = tensor(inserted)
    if (inserted.target != aten.unsqueeze.default or len(inserted.args) != 2
            or inserted.kwargs or tuple(inserted.users) != (expanded,)
            or _dim(inserted.args[1], rank) != rank - 1):
        raise ValueError('row gather requires one trailing singleton index axis')

    indices = inserted.args[0]
    index_value = tensor(indices)
    expected = tuple(index_value.shape) + (table_value.shape[-1],)
    if (len(expected) != rank or tuple(inserted_value.shape) != expected[:-1] + (1,)
            or not isinstance(sizes, (list, tuple)) or len(sizes) != rank
            or any(type(size) is not int or size not in (-1, actual)
                   for size, actual in zip(sizes[:-1], expected[:-1]))
            or type(sizes[-1]) is not int or sizes[-1] != expected[-1]
            or tuple(expanded_value.shape) != expected
            or (expected[-1] > 1 and expanded_value.stride(-1) != 0)
            or expanded_value.dtype != index_value.dtype or inserted_value.dtype != index_value.dtype):
        raise ValueError('row gather requires exactly one index shared by every column')

    consumed = {expanded, inserted}
    consumer = inserted
    # Full indexing slices arise from ``indices[:, :, None]`` in exported code.
    while (indices.target == aten.slice.Tensor and tuple(indices.users) == (consumer,)
           and not indices.kwargs and 1 <= len(indices.args) <= 5):
        source, *attributes = indices.args
        dim, start, stop, step = attributes + [0, None, None, 1][len(attributes):]
        source_value = tensor(source)
        if source_value.shape != index_value.shape or source_value.dtype != index_value.dtype:
            break
        dim = _dim(dim, source_value.ndim)
        geometry = normalize_slice(source_value.shape[dim], start, stop, step)
        if (geometry.start, geometry.stop, geometry.step) != (0, source_value.shape[dim], 1):
            break
        consumed.add(indices)
        consumer, indices, index_value = indices, source, source_value

    # Older Torch callers may explicitly widen validated int32 IDs for gather.
    source = exclusive_int32_index_source(indices, consumer)
    if source is not None:
        consumed.add(indices)
        consumer, indices, index_value = indices, source, tensor(source)

    attrs = {}
    if (indices.target in (aten.clamp.default, aten.clamp_min.default)
            and tuple(indices.users) == (consumer,) and 1 <= len(indices.args) <= 3):
        positional = dict(zip(('min', 'max'), indices.args[1:]))
        permitted = {'min', 'max'} if indices.target == aten.clamp.default else {'min'}
        if (not (set(positional) - permitted or set(indices.kwargs) - permitted
                 or positional.keys() & indices.kwargs.keys())):
            bounds = positional | dict(indices.kwargs)
            source = indices.args[0]
            source_value = tensor(source)
            if (type(bounds.get('min')) is int and bounds['min'] == 0 and bounds.get('max') is None
                    and source_value.dtype == torch.int32 and source_value.shape == index_value.shape):
                consumed.add(indices)
                indices, index_value = source, source_value
                attrs = {'clamp_zero': True}

    index_spec = _spec(index_value)
    if index_spec['dtype'] == 'int64' and indices.op == 'placeholder':
        index_spec['dtype'] = 'int32'
    program = build_row_gather([_spec(table_value), index_spec], attrs)
    if _spec(tensor(node)) != {'shape': program.shape, 'stride': program.output_stride, 'dtype': program.dtype}:
        raise ValueError('row gather result differs from the original gather ABI')
    return [table, indices], attrs, consumed


def build_row_gather(specs, attrs):
    if (len(specs) != 2 or not isinstance(attrs, dict)
            or set(attrs) not in (set(), {'clamp_zero'}, {'wrap_negative'}, {'dim'}, {'dim', 'vector'})
            or 'vector' in attrs and attrs['vector'] is not True
            or any(type(attrs.get(key, False)) is not bool for key in ('clamp_zero', 'wrap_negative'))):
        raise ValueError('row gather needs a table and checked int32 indices')
    if 'dim' in attrs:
        return _element_gather(specs, attrs['dim'], vector=attrs.get('vector', False))
    table, indices = specs
    shape, index_shape = (_shape(spec['shape']) for spec in specs)
    if ((len(shape), len(index_shape)) not in ((2, 1), (3, 2))
            or (len(shape) == 3 and (shape[0] != 1 or index_shape[0] != 1))):
        raise ValueError('row gather requires rank two or batch-one rank three')
    rows, cols = shape[-2:]
    count = index_shape[-1]
    dtype = table['dtype']
    if dtype not in ('bfloat16', 'float32') or indices['dtype'] != 'int32' or rows > 2**31:
        raise ValueError('row gather requires a BF16/FP32 table and a signed int32 index range')
    if attrs.get('wrap_negative') and (len(shape) != 2 or rows >= 2**31):
        raise ValueError('wrapped row gather requires a rank-two table within signed int32')
    for spec, dimensions in zip(specs, (shape, index_shape)):
        strides = spec['stride']
        if (len(strides) != len(dimensions) or any(type(n) is not int or n < 0 for n in strides)
                or not _dense(dimensions, strides)):
            raise ValueError('row gather requires dense operands')

    element = {'bfloat16': 'bf16', 'float32': 'f32'}[dtype]
    axes = f'V={rows}, D={cols}, I={count}'
    fixed = f'    assert V == {rows}\n    assert D == {cols}\n    assert I == {count}\n'

    def lookup(value):
        if attrs.get('wrap_negative'):
            return 'safe_indices', f'''    tail_indices: [I]/i32 = tk.Elementwise(
        %0 = read({value})
        %1 = ve.exec(%0 +_fxp i{rows})
        write.to([I]/i32)
    )
    safe_indices: [I]/i32 = tk.Elementwise(
        %0 = read({value})
        %1 = read(tail_indices)
        %2 = ve.exec(if %0 < i0 {{ %1 }} else {{ %0 }})
        write.to([I]/i32)
    )
'''
        if not attrs.get('clamp_zero', False):
            return value, ''
        return 'safe_indices', f'''    safe_indices: [I]/i32 = tk.Elementwise(
        %0 = read({value})
        %1 = ve.exec(if %0 < i0 {{ i0 }} else {{ %0 }})
        write.to([I]/i32)
    )
'''
    if len(shape) == 2:
        value, clamp = lookup('indices')
        dsl = f'''def row_gather<{axes}>(table: [V, D]/{element}, indices: [I]/i32) -> [I, D]/{element}:
{fixed}{clamp}    y: [I, D]/{element} = gather(table, {value}, V)
    return y
'''
    else:
        value, clamp = lookup('packed_indices')
        dsl = f'''def row_gather<B=1, {axes}>(table: [B, V, D]/{element}, indices: [B, I]/i32) -> [B, I, D]/{element}:
    assert B == 1
{fixed}    packed_table: [V, D]/{element} = reshape(table)
    packed_indices: [I]/i32 = reshape(indices)
{clamp}    packed_rows: [I, D]/{element} = gather(packed_table, {value}, V)
    y: [B, I, D]/{element} = reshape(packed_rows)
    return y
'''
    output = (*index_shape, cols)
    return RowGatherProgram(dsl, output, dtype, _strides(output))


def _element_gather(specs, dim, *, vector):
    table, indices = specs
    shape, index_shape = (_shape(spec['shape']) for spec in specs)
    dtype = table['dtype']
    if dtype not in ('float32', 'bfloat16') or indices['dtype'] != 'int32':
        raise ValueError('element gather needs a BF16/FP32 table and int32 device indices')
    if not 1 <= len(shape) <= 5 or len(index_shape) != (1 if vector else len(shape)):
        raise ValueError('element gather requires equal static rank in 1..5 or one index vector')
    dim = _dim(dim, len(shape))
    output = shape[:dim] + index_shape + shape[dim+1:] if vector else index_shape
    if any(n > shape[i] for i, n in enumerate(output) if i != dim):
        raise ValueError('element gather exceeds a non-indexed input axis')
    if any(len(spec['stride']) != len(s) or not _dense(s, spec['stride'])
           for s, spec in zip((shape, index_shape), specs)):
        raise ValueError('element gather requires dense operands')
    count, selected = prod(shape), prod(output)
    # SDK gather needs a payload axis. Replicate bitwise words into a 16-byte row.
    if 16 * (count + selected) > 64 << 20:
        raise ValueError('element gather row buffers exceed 64 MiB')
    element, lanes = ('f32', 4) if dtype == 'float32' else ('bf16', 8)
    inputs = [f'T{i}' for i in range(len(shape))]
    outputs = [f'J{i}' for i in range(len(output))]
    sizes = dict(zip(inputs + outputs, shape + output)) | {'V': count, 'O': selected, 'P': lanes, 'K': 1}
    geometry = lambda axes, typ: f'[{", ".join(axes)}]/{typ}'
    table_type, result_type = geometry(inputs, element), geometry(outputs, element)
    indices_type = geometry(outputs, 'i32')
    binds = ', '.join(f'{a}={n}' for a, n in sizes.items())
    index_input = geometry([outputs[dim]], 'i32') if vector else indices_type
    free_axes = ([name for i, name in enumerate(outputs) if i != dim] if vector else [])
    extra_axes = ''.join(f'{name}: Axis, ' for name in free_axes)
    source = f'def element_gather<{binds}>(table: {table_type}, indices: {index_input}, {extra_axes}V: Axis, O: Axis, P: Axis, K: Axis) -> {result_type}:\n'
    lines = [source.rstrip(), *(f'    assert {a} == {n}' for a, n in sizes.items())]
    strides = _strides(shape)
    def emit(name, values, expression):
        lines.append(f'    {name}: {indices_type} = tk.Elementwise(')
        lines.extend(f'        %{i} = read({v})' for i, v in enumerate(values))
        lines.extend([f'        %{len(values)} = ve.exec({expression})', f'        write.to({indices_type})', '    )'])
        return name

    # The static table bound proves the scaled offsets fit signed i32.
    offsets = 'indices'
    if free_axes:
        lines.extend([f'    grid: {indices_type} = tk.TensorOperation(',
                      f'        %0 = read(indices, broadcast_to=[{", ".join(outputs)}])',
                      f'        write.to({indices_type})', '    )'])
        offsets = 'grid'
    if strides[dim] != 1:
        offsets = emit('scaled', [offsets], f'%0 *_i i{strides[dim]}')
    for i, (axis, n, stride) in enumerate(zip(outputs, output, strides)):
        if i == dim or n == 1:
            continue
        lines.append(f'    base{i}: [{axis}]/i32 = arange(start=0, {n*stride}, step={stride})')
        offsets = emit(f'offsets{i}', [offsets, f'base{i}'], '%0 +_fxp %1')
    lines.append(f'    linear: [O]/i32 = reshape({offsets})')
    result = emit_flat_gather(lines, table='table', index='linear', size_axis='V', count_axis='O',
                              pad_axis='P', first_axis='K', dtype=element, output_axes=outputs, prefix='')
    lines.append(f'    return {result}')
    return RowGatherProgram('\n'.join(lines) + '\n', output, dtype, _strides(output))


def compile_row_gather(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    program = build_row_gather(specs, attrs)
    maximum = specs[0]['shape'][attrs.get('dim', -2)]
    minimum = -(2**31) if attrs.get('clamp_zero') else -maximum if attrs.get('wrap_negative') else 0
    base = {
        'inputs': [dict(spec, name=f'p{i}', kind='user_input', user_index=i) for i, spec in enumerate(specs)],
        'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                     'stride': list(program.output_stride)}],
        'input_constraints': [{'input': 'p1', 'kind': 'integer_range',
                               'minimum': minimum,
                               'maximum_exclusive': maximum}],
        'source_identity': {'kind': 'public-broadcast-row-gather'},
        'tcl_rule': 'broadcast_row_gather_i32_v1',
    }
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
