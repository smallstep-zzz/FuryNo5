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


def _spatial_crop_rows(shape, dtype, operations):
    """Copy a bounded NCHW spatial crop directly into contiguous channel rows."""
    if (dtype != 'f32' or len(shape) != 4 or shape[0] != 1
            or not 2 <= shape[1] <= 16 or prod(shape) > 1 << 20
            or not isinstance(operations, (list, tuple)) or len(operations) != 7
            or any(not isinstance(op, dict) for op in operations)):
        return None
    y, a, x, b, permutation, c, view = operations
    if ([op.get('op') for op in operations] !=
            ['slice', 'contiguous', 'slice', 'contiguous', 'permute', 'contiguous', 'view']
            or any(set(op) != {'op'} for op in (a, b, c))
            or set(permutation) != {'op', 'dims'} or permutation['dims'] != [0, 2, 3, 1]
            or set(view) != {'op', 'shape'}):
        return None
    spans = []
    for spec, dim, size in ((y, 2, shape[2]), (x, 3, shape[3])):
        if (set(spec) != {'op', 'dim', 'start', 'end', 'step'}
                or type(spec['dim']) is not int or spec['dim'] != dim
                or any(type(spec[key]) is not int for key in ('start', 'end', 'step'))
                or spec['step'] not in (1, 2)):
            return None
        span = range(*slice(spec['start'], spec['end'], spec['step']).indices(size))
        if len(span) < 2:
            return None
        spans.append(span)
    h, w = spans
    channels, height, width = shape[1:]
    count = len(h) * len(w)
    if view['shape'] != [count, channels] or any(type(n) is not int for n in view['shape']):
        return None
    axes = dict(B=1, C=channels, H=height, W=width, S=height * width, Y=len(h), X=len(w), P=count)
    bindings = ', '.join(f'{name}={size}' for name, size in axes.items())
    checks = '\n'.join(f'    assert {name} == {size}' for name, size in axes.items())
    source = f'''def layout<{bindings}>(
    value: [B, C, H, W]/f32, S: Axis, Y: Axis, X: Axis, P: Axis
) -> [P, C]/f32:
{checks}
    nchw: [C, S]/f32 = reshape(value)
    pixels: [S, C]/f32 = tk.TensorOperation(
        %0 = read(nchw)
        write.to([S, C]/f32)
    )
    rows: [Y]/i32 = arange(start={h.start * width}, {h.stop * width}, step={h.step * width})
    cols: [X]/i32 = arange(start={w.start}, {w.stop}, step={w.step})
    row_grid: [Y, X]/i32 = tk.TensorOperation(
        %0 = read(rows, broadcast_to=[Y, X])
        write.to([Y, X]/i32)
    )
    address: [Y, X]/i32 = tk.Elementwise(
        %0 = read(row_grid)
        %1 = read(cols)
        %2 = ve.exec(%0 +_fxp %1)
        write.to([Y, X]/i32)
    )
    indices: [P]/i32 = reshape(address)
    result: [P, C]/f32 = gather(pixels, indices, S)
    return result
'''
    return LayoutProgram(source, shape, (count, channels), dtype, (channels, 1), logical_contiguous=True)


def build_layout(input_shape, dtype, operations):
    """Build one TCL region from trusted static attributes, never source strings.

    ``operations`` is a sequence of dictionaries with ``op`` and the matching
    static attributes: unsqueeze(dim), expand(shape), slice(dim,start,end,step),
    select(dim,index), permute(dims), tile(repeats), repeat_interleave(dim,repeats),
    view/reshape(shape), alias(), clone/contiguous().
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
    crop = _spatial_crop_rows(original, dtype, operations)
    if crop is not None:
        return crop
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

    def gatherable(shape, *, minimum_bytes=1 << 20):
        return (dtype == 'f32' and 3 <= len(shape) <= 6 and shape[-1] % 8 == 0
                and minimum_bytes <= prod(shape) * 4 <= 64 << 20)

    def gather_rows(source, target, offset=0):
        """Materialize a permutation of complete, contiguous innermost rows."""
        prefix = f'g{len(lines)}_'
        row_axes = [a for a in target[:-1] if sizes[a] != 1]
        if not row_axes:
            row_axes = target[:-1]
        row_shape = [sizes[a] for a in source[:-1]]
        strides = dict(zip(source[:-1], _strides(row_shape)))
        source_rows = axis(prod(row_shape))
        output_rows = axis(prod(sizes[a] for a in row_axes))
        lane = target[-1]
        base, grid_value, offsets, indices = (prefix + name for name in ('base', 'grid', 'offsets', 'indices'))
        lines.append(f'    {base}: {typed([source_rows, lane])} = reshape({value})')
        coords = []
        for i, name in enumerate(row_axes):
            start = offset if i == 0 else 0
            step = strides[name]
            coord = prefix + f'coord{i}'
            expr = f'full({start})' if sizes[name] == 1 else (
                f'arange(start={start}, {start + sizes[name] * step}, step={step})')
            lines.append(f'    {coord}: [{name}]/i32 = {expr}')
            coords.append(coord)
        grid = '[' + ', '.join(row_axes) + ']'
        lines.append(f'    {grid_value}: {grid}/i32 = tk.TensorOperation(\n'
                     f'        %0 = read({coords[0]}, broadcast_to={grid})\n'
                     f'        write.to({grid}/i32)\n    )')
        if len(coords) > 1:
            body = [f'        %{i} = read({part})' for i, part in enumerate([grid_value, *coords[1:]])]
            total = 0
            for i in range(1, len(coords)):
                dest = len(coords) + i - 1
                body.append(f'        %{dest} = ve.exec(%{total} +_fxp %{i})')
                total = dest
            lines.append(f'    {offsets}: {grid}/i32 = tk.Elementwise(\n' + '\n'.join(body)
                         + f'\n        write.to({grid}/i32)\n    )')
        indices_from = offsets if len(coords) > 1 else grid_value
        lines.append(f'    {indices}: [{output_rows}]/i32 = reshape({indices_from})')
        emit([output_rows, lane], f'gather({base}, {indices}, {source_rows})')
        emit(target, f'reshape({value})')

    spatial_repeat = (len(original) == 4 and dtype == 'f32'
                      and 256 << 10 <= prod(original) * 4 <= 1 << 20
                      and len(operations) == 2
                      and all(isinstance(op, dict) and set(op) == {'op', 'dim', 'repeats'}
                              and op['op'] == 'repeat_interleave'
                              and type(op['dim']) is int and op['dim'] % 4 == dim
                              and -4 <= op['dim'] < 4
                              and type(op['repeats']) is int and op['repeats'] == 2
                              for op, dim in zip(operations, (2, 3))))
    if spatial_repeat:
        # A second identical lane satisfies gather's row geometry without float arithmetic.
        flat, count, row = axis(prod(original)), axis(prod(original) * 4), axis(2)
        rh, rw = axis(2), axis(2)
        grid = [*input_axes[:3], rh, input_axes[3], rw]
        lines.append(f'    spatial_positions: [{flat}]/i32 = arange(start=0, {prod(original)})')
        lines.append(f'    spatial_grid: {typed(input_axes).replace("/f32", "/i32")} = reshape(spatial_positions)')
        index_type = typed(grid).replace('/f32', '/i32')
        lines.append(f'    spatial_repeated: {index_type} = tk.TensorOperation(\n'
                     f'        %0 = read(spatial_grid, broadcast_to=[{", ".join(grid)}])\n'
                     f'        write.to({index_type})\n    )')
        lines.append(f'    spatial_indices: [{count}]/i32 = reshape(spatial_repeated)')
        emit([flat], f'reshape({value})')
        fetch_write([flat, row], broadcast=True)
        emit([count, row], f'gather({value}, spatial_indices, {flat})')
        emit([count], f'slice({value}, {row}, 0)')
        output = (*original[:2], original[2] * 2, original[3] * 2)
        axes = [*input_axes[:2], axis(output[2]), axis(output[3])]
        emit(axes, f'reshape({value})')
        logical_strides = _strides(output)
        operations = []

    if (gatherable(original) and len(operations) >= 2
            and all(isinstance(op, dict) for op in operations[:2])
            and set(operations[0]) == {'op', 'dim', 'index'} and operations[0]['op'] == 'select'
            and set(operations[1]) == {'op', 'dims'} and operations[1]['op'] == 'permute'):
        dim = _dim(operations[0]['dim'], len(original))
        dims = tuple(_dim(i, len(original) - 1) for i in operations[1]['dims'])
        if dim != len(original) - 1 and sorted(dims) == list(range(len(original) - 1)) and dims[-1] == len(original) - 2:
            index = _dim(operations[0]['index'], original[dim])
            kept = [i for i in range(len(original)) if i != dim]
            order = [kept[i] for i in dims]
            axes = [input_axes[i] for i in order]
            gather_rows(input_axes, axes, index * _strides(original[:-1])[dim])
            logical_strides = tuple(logical_strides[i] for i in order)
            operations = operations[2:]

    allowed = {'unsqueeze': {'dim'}, 'expand': {'shape'}, 'tile': {'repeats'}, 'slice': {'dim', 'start', 'end', 'step'},
               'select': {'dim', 'index'}, 'permute': {'dims'}, 'reshape': {'shape'},
               'repeat_interleave': {'dim', 'repeats'},
               'view': {'shape'}, 'clone': set(), 'contiguous': set(), 'alias': set()}
    for spec in operations:
        if not isinstance(spec, dict) or spec.get('op') not in allowed:
            raise ValueError('unsupported static layout operation')
        op = spec['op']
        if set(spec) - {'op'} - allowed[op]:
            raise ValueError(f'unqualified {op} attributes')
        if op == 'alias':
            continue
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
        elif op == 'tile':
            repeats = _shape(spec['repeats'])
            if len(repeats) > len(axes):
                axes = [axis(1) for _ in range(len(repeats) - len(axes))] + axes
                emit(axes, f'reshape({value})')
            repeats = (1,) * (len(axes) - len(repeats)) + repeats
            target = [sizes[name] * repeat for name, repeat in zip(axes, repeats)]
            if prod(target) * {'bf16': 2, 'f32': 4, 'i32': 4, 'i64': 8}[dtype] > 64 << 20:
                raise ValueError('tile output exceeds 64 MiB')
            # Interleave missing repetition axes with input axes, then merge each pair.
            expanded = [part for name, repeat in zip(axes, repeats)
                        for part in ((axis(repeat), name) if repeat > 1 else (name,))]
            fetch_write(expanded, broadcast=expanded != axes)
            if expanded != axes:
                axes = [axis(size) for size in target]
                emit(axes, f'reshape({value})')
            logical_strides = _strides(target)
        elif op == 'repeat_interleave':
            dim = _dim(spec['dim'], len(axes))
            repeat = _integer(spec['repeats'])
            target = list(shape)
            target[dim] *= repeat
            if repeat < 1 or prod(target) * {'bf16': 2, 'f32': 4, 'i32': 4, 'i64': 8}[dtype] > 64 << 20:
                raise ValueError('repeat_interleave exceeds bounded layout geometry')
            if dim == len(axes)-2 and dtype in ('bf16', 'f32') and shape[-1] >= 32 and shape[-1] % 8 == 0:
                # Each repeated head is one complete row. Broadcast its index,
                # then gather the rows with the existing static layout ABI.
                rows = axis(prod(shape[:-1]))
                count = axis(repeat)
                out = axis(prod(target[:-1]))
                lane = axes[-1]
                prefix = f'r{len(lines)}_'
                table, seq, expanded, indices = (prefix + name for name in ('table', 'seq', 'repeat', 'indices'))
                lines.append(f'    {table}: {typed([rows, lane])} = reshape({value})')
                lines.append(f'    {seq}: [{rows}]/i32 = arange(start=0, {prod(shape[:-1])}, step=1)')
                lines.append(f'    {expanded}: [{rows}, {count}]/i32 = tk.TensorOperation(\n'
                             f'        %0 = read({seq}, broadcast_to=[{rows}, {count}])\n'
                             f'        write.to([{rows}, {count}]/i32)\n    )')
                lines.append(f'    {indices}: [{out}]/i32 = reshape({expanded})')
                emit([out, lane], f'gather({table}, {indices}, {rows})')
            else:
                expanded = axes[:dim+1] + [axis(repeat)] + axes[dim+1:]
                fetch_write(expanded, broadcast=True)
            axes = [axis(size) for size in target]
            emit(axes, f'reshape({value})')
            logical_strides = _strides(target)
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
            output_axes = [axes[i] for i in dims]
            # A two-block permutation can use a 2D transpose. Rank-six window
            # permutations can need whole-row gather even below 1 MiB.
            target = [name for name in output_axes if sizes[name] != 1]
            positions = {name: i for i, name in enumerate(target)}
            runs = []
            for name in axes:
                if name not in positions:
                    continue
                if runs and positions[name] == positions[runs[-1][-1]] + 1:
                    runs[-1].append(name)
                else:
                    runs.append([name])
            if len(runs) == 2 and len(axes) > 2:
                merged = [run[0] if len(run) == 1 else axis(prod(sizes[name] for name in run)) for run in runs]
                emit(merged, f'reshape({value})')
                fetch_write(list(reversed(merged)))
                emit(output_axes, f'reshape({value})')
            elif (len(runs) > 2 and dims[-1] == len(axes) - 1
                    and gatherable(shape, minimum_bytes=512 << 10 if len(shape) == 6 else 1 << 20)
                    and _dense(shape, logical_strides)):
                gather_rows(axes, output_axes)
            else:
                fetch_write(output_axes)
            axes = output_axes
            if logical_strides is not None:
                logical_strides = tuple(logical_strides[i] for i in dims)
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
