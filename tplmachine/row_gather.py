"""Exact row gathers with checked external int32 indices and public TCL gather."""

from dataclasses import dataclass

from .static_slices import normalize_slice
from .tcl_layout import _dense, _dim, _shape, _strides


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


def row_gather_index_range(spec, rows, *, clamp_zero=False):
    """Intersect this lookup's bounds with any existing external input guard."""
    if spec.get('kind') not in ('user_input', 'parameter', 'buffer') or spec.get('dtype') != 'int32':
        raise ValueError('row gather needs an externally checked int32 index range')
    minimum = -(2**31) if clamp_zero else 0
    old = spec.get('value_range', {'min': minimum, 'max_exclusive': rows})
    low, high = max(minimum, old['min']), min(rows, old['max_exclusive'])
    if low >= high:
        raise ValueError('row gather has an empty index range')
    return {'min': low, 'max_exclusive': high}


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
    if (node.target != aten.gather.default or len(node.args) != 3
            or set(node.kwargs) - {'sparse_grad'} or node.kwargs.get('sparse_grad', False) is not False):
        raise ValueError('row gather expects the static dense aten.gather overload')
    table, dim, expanded = node.args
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

    def spec(value):
        return {'shape': tuple(value.shape), 'stride': value.stride(),
                'dtype': str(value.dtype).removeprefix('torch.')}

    program = build_row_gather([spec(table_value), spec(index_value)], attrs)
    if spec(tensor(node)) != {'shape': program.shape, 'stride': program.output_stride, 'dtype': program.dtype}:
        raise ValueError('row gather result differs from the original gather ABI')
    return [table, indices], attrs, consumed


def build_row_gather(specs, attrs):
    if (len(specs) != 2 or not isinstance(attrs, dict) or set(attrs) - {'clamp_zero'}
            or type(attrs.get('clamp_zero', False)) is not bool):
        raise ValueError('row gather needs a table and checked int32 indices')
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
    for spec, dimensions in zip(specs, (shape, index_shape)):
        strides = spec['stride']
        if (len(strides) != len(dimensions) or any(type(n) is not int or n < 0 for n in strides)
                or not _dense(dimensions, strides)):
            raise ValueError('row gather requires dense operands')

    element = {'bfloat16': 'bf16', 'float32': 'f32'}[dtype]
    axes = f'V={rows}, D={cols}, I={count}'
    fixed = f'    assert V == {rows}\n    assert D == {cols}\n    assert I == {count}\n'

    def lookup(value):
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
{fixed}{clamp}    return gather(table, {value}, V)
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


def compile_row_gather(specs, attrs, *, artifact_root=None):
    from .tcl_compiler import compile_source

    program = build_row_gather(specs, attrs)
    base = {
        'inputs': [dict(spec, name=f'p{i}', kind='user_input', user_index=i) for i, spec in enumerate(specs)],
        'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                     'stride': list(program.output_stride)}],
        'input_constraints': [{'input': 'p1', 'kind': 'integer_range',
                               'minimum': -(2**31) if attrs.get('clamp_zero', False) else 0,
                               'maximum_exclusive': specs[0]['shape'][-2]}],
        'source_identity': {'kind': 'public-broadcast-row-gather'},
        'tcl_rule': 'broadcast_row_gather_i32_v1',
    }
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract
