"""Static, dtype-preserving layout regions expressed in public TCL syntax.

These are dense output *values*, not PyTorch alias/stride promises. Admit only
mutation-free inference regions; the compiler decides physical copies. No model
names, Python eval, numeric arithmetic, implicit cast, or CPU model fallback.
"""
from dataclasses import dataclass
from math import prod

from .static_slices import normalize_slice


@dataclass(frozen=True)
class LayoutProgram:
    dsl: str
    input_shape: tuple
    output_shape: tuple
    dtype: str
    output_stride: tuple
    storage_contract: str = 'dense_value_only; aliasing_not_preserved; physical_copy_unknown'
    logical_contiguous: bool = False


def _integer(value):
    if type(value) is not int:
        raise ValueError('layout attributes require static integers')
    return value


def _shape(value):
    shape = tuple(_integer(x) for x in value)
    if not shape or any(x <= 0 for x in shape):
        raise ValueError('layout requires positive static tensor dimensions')
    return shape


def _dim(value, rank, *, insertion=False):
    value = _integer(value)
    width = rank + int(insertion)
    if not -width <= value < width:
        raise ValueError('layout dimension out of range')
    return value % width


def _strides(shape):
    return tuple(prod(shape[i+1:]) for i in range(len(shape)))


def _dense(shape, strides):
    if strides is None:
        return False
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


def build_layout(input_shape, dtype, operations):
    """Build one TCL region from trusted static attributes, never source strings.

    ``operations`` is a sequence of dictionaries with ``op`` and the matching
    static attributes: unsqueeze(dim), expand(shape), slice(dim,start,end,step),
    select(dim,index), permute(dims), view/reshape(shape), clone/contiguous().
    Positive nonunit slices require another non-singleton axis for gather rows.
    Empty/scalar outputs and noncontiguous *inputs* need
    a separate contract. Output storage is dense even for logical view/expand.
    """
    original = _shape(input_shape)
    logical_strides = _strides(original)
    try:
        dtype = {'bfloat16': 'bf16', 'bf16': 'bf16', 'float32': 'f32',
                 'f32': 'f32', 'int32': 'i32', 'i32': 'i32', 'int64': 'i64', 'i64': 'i64'}[dtype]
    except (KeyError, TypeError):
        raise ValueError('layout supports BF16, FP32, int32 and int64 without casts') from None
    sizes = {}

    def axis(size):
        name = f'A{len(sizes)}'
        sizes[name] = size
        return name

    axes = [axis(size) for size in original]
    input_axes = list(axes)
    lines = []
    value = 'value'

    def typed(target):
        return f'[{", ".join(target)}]/{dtype}'

    def emit(target, expression):
        nonlocal value
        result = f'v{len(lines)}'
        lines.append(f'    {result}: {typed(target)} = {expression}')
        value = result

    def fetch_write(target, broadcast=False):
        read = f'read({value}'
        if broadcast:
            read += f', broadcast_to=[{", ".join(target)}]'
        read += ')'
        emit(target, 'tk.TensorOperation(\n'
             f'        %0 = {read}\n'
             f'        write.to({typed(target)})\n    )')

    allowed = {'unsqueeze': {'dim'}, 'expand': {'shape'}, 'slice': {'dim', 'start', 'end', 'step'},
               'select': {'dim', 'index'}, 'permute': {'dims'}, 'reshape': {'shape'},
               'view': {'shape'}, 'clone': set(), 'contiguous': set()}
    for spec in operations:
        if not isinstance(spec, dict) or spec.get('op') not in allowed:
            raise ValueError('unsupported static layout operation')
        op = spec['op']
        if set(spec) - {'op'} - allowed[op]:
            raise ValueError(f'unqualified {op} attributes')
        shape = tuple(sizes[a] for a in axes)
        if op == 'unsqueeze':
            dim = _dim(spec['dim'], len(axes), insertion=True)
            if logical_strides is not None:
                stride = logical_strides[dim] * shape[dim] if dim < len(shape) else 1
                logical_strides = logical_strides[:dim] + (stride,) + logical_strides[dim:]
            axes = axes[:dim] + [axis(1)] + axes[dim:]
            emit(axes, f'reshape({value})')
        elif op in ('reshape', 'view'):
            dense = _dense(shape, logical_strides)
            if op == 'view' and not dense:
                raise ValueError('view requires proven logical contiguous input; use reshape or contiguous explicitly')
            target = tuple(_integer(x) for x in spec['shape'])
            if target.count(-1) == 1 and all(x > 0 or x == -1 for x in target):
                known = prod(x for x in target if x != -1)
                if prod(shape) % known:
                    raise ValueError('reshape cannot infer an integral dimension')
                target = tuple(prod(shape) // known if x == -1 else x for x in target)
            target = _shape(target)
            if prod(target) != prod(shape):
                raise ValueError('reshape must preserve element count')
            # Noncontiguous reshape may copy or preserve strides. Do not guess.
            logical_strides = _strides(target) if dense else None
            axes = [axis(size) for size in target]
            emit(axes, f'reshape({value})')
        elif op == 'expand':
            target = tuple(_integer(x) for x in spec['shape'])
            leading = len(target) - len(axes)
            if leading < 0:
                raise ValueError('expand cannot reduce rank')
            kept, expanded, expanded_strides = [], [], []
            for i, size in enumerate(target):
                old = axes[i-leading] if i >= leading else None
                if size == -1 and old is not None:
                    size = sizes[old]
                if size <= 0 or (old is not None and sizes[old] not in (1, size)):
                    raise ValueError('expand requires compatible singleton dimensions')
                if old is not None and sizes[old] == size:
                    kept.append(old)
                    expanded.append(old)
                    expanded_strides.append(logical_strides[i-leading] if logical_strides is not None else 0)
                else:
                    expanded.append(axis(size))
                    expanded_strides.append(0)
            if kept != axes:
                emit(kept, f'reshape({value})')
            fetch_write(expanded, broadcast=True)
            axes = expanded
            logical_strides = tuple(expanded_strides) if logical_strides is not None else None
        elif op == 'slice':
            dim = _dim(spec.get('dim', 0), len(axes))
            geometry = normalize_slice(shape[dim], spec.get('start'), spec.get('end'), spec.get('step', 1))
            if not geometry.count:
                raise ValueError('empty layout outputs are not qualified')
            prior_axes = list(axes)
            old = axes[dim]
            axes = axes[:dim] + [axis(geometry.count)] + axes[dim+1:]
            if geometry.step == 1:
                emit(axes, f'slice({value}, {old}, {geometry.start})')
            else:
                output_shape = tuple(sizes[a] for a in axes)
                element_bytes = {'bf16': 2, 'f32': 4, 'i32': 4, 'i64': 8}[dtype]
                other_size = prod(shape[:dim] + shape[dim+1:])
                if other_size <= 1:
                    raise ValueError('nonunit slice gather needs another non-singleton row axis')
                working_bytes = (prod(original) + 2*prod(shape) + 3*prod(output_shape))*element_bytes + geometry.count*4
                if (len(shape) > 5 or shape[dim] > (1 << 31)-1
                        or working_bytes > 128 << 20):
                    raise ValueError('strided slice needs rank1..5/int32 indices and working set within128MiB')
                others = prior_axes[:dim] + prior_axes[dim+1:]
                ordered = [old] + others
                fetch_write(ordered)
                packed = axis(other_size)
                emit([old, packed], f'reshape({value})')
                index_name = f'indices{len(lines)}'
                lines.append(f'    {index_name}: [{axes[dim]}]/i32 = arange(start={geometry.start}, {geometry.stop}, step={geometry.step})')
                emit([axes[dim], packed], f'gather({value}, {index_name}, {old})')
                emit([axes[dim]] + others, f'reshape({value})')
                fetch_write(axes)
                if logical_strides is not None:
                    logical_strides = logical_strides[:dim] + (logical_strides[dim]*geometry.step,) + logical_strides[dim+1:]
        elif op == 'select':
            dim = _dim(spec['dim'], len(axes))
            index = _integer(spec['index'])
            if not -shape[dim] <= index < shape[dim]:
                raise ValueError('select index out of range')
            if len(axes) == 1:
                raise ValueError('scalar layout outputs are not qualified')
            index %= shape[dim]
            old = axes[dim]
            axes = axes[:dim] + axes[dim+1:]
            if logical_strides is not None:
                logical_strides = logical_strides[:dim] + logical_strides[dim+1:]
            emit(axes, f'slice({value}, {old}, {index})')
        elif op == 'permute':
            dims = tuple(_dim(x, len(axes)) for x in spec['dims'])
            if sorted(dims) != list(range(len(axes))):
                raise ValueError('permute requires each dimension once')
            axes = [axes[i] for i in dims]
            if logical_strides is not None:
                logical_strides = tuple(logical_strides[i] for i in dims)
            fetch_write(axes)
        else:
            if op == 'contiguous':
                logical_strides = _strides(shape)
            # clone defaults to preserve_format; it does not prove contiguity.
            fetch_write(axes)
    if not lines:
        fetch_write(axes)
    bindings = ', '.join(f'{a}={size}' for a, size in sizes.items())
    parameters = [f'    value: {typed(input_axes)}']
    parameters += [f'    {a}: Axis' for a in sizes if a not in input_axes]
    source = f'def layout<{bindings}>(\n' + ',\n'.join(parameters) + f'\n) -> {typed(axes)}:\n'
    source += ''.join(f'    assert {a} == {size}\n' for a, size in sizes.items())
    source += '\n'.join(lines) + f'\n    return {value}\n'
    output = tuple(sizes[a] for a in axes)
    return LayoutProgram(source, original, output, dtype, _strides(output),
                         logical_contiguous=_dense(output, logical_strides))
