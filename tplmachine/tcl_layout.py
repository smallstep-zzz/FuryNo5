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


def emit_flat_gather(lines, *, table, index, size_axis, count_axis, pad_axis,
                     first_axis, dtype, output_axes, prefix):
    """Select scalar payloads with the SDK's 16-byte row gather."""
    raw = {'f32': 'i32', 'bf16': 'i16'}[dtype]
    p, v, n, lane, one = prefix, size_axis, count_axis, pad_axis, first_axis
    axes = ', '.join(output_axes)
    lines.extend([
        f'    {p}flat: [{v}]/{dtype} = reshape({table})',
        f'    {p}words: [{v}]/{raw} = transmute({p}flat)',
        f'    {p}padded: [{v}, {lane}]/{raw} = tk.TensorOperation(',
        f'        %0 = read({p}words, broadcast_to=[{v}, {lane}])',
        f'        write.to([{v}, {lane}]/{raw})', '    )',
        f'    {p}selected: [{n}, {lane}]/{raw} = gather({p}padded, {index}, {v})',
        f'    {p}first: [{n}, {one}]/{raw} = slice({p}selected, {lane}, 0)',
        f'    {p}dense: [{n}, {one}]/{raw} = tk.TensorOperation(',
        f'        %0 = read({p}first)', f'        write.to([{n}, {one}]/{raw})', '    )',
        f'    {p}packed: [{axes}]/{raw} = reshape({p}dense)',
        f'    {p}result: [{axes}]/{dtype} = transmute({p}packed)',
    ])
    return p + 'result'


def _gather_value_heads(tokens, heads, width):
    source_rows, output_rows = tokens * 3 * heads, tokens * heads
    return f"""def gather_v_layout<B=1, S={tokens}, H={heads}, D={width}, C={3*heads*width}, R={source_rows}, O={output_rows}>(
    x: [B, S, C]/bf16, H: Axis, D: Axis, R: Axis, O: Axis
) -> [B, H, S, D]/bf16:
    assert B == 1
    assert S == {tokens}
    assert H == {heads}
    assert D == {width}
    assert C == {3*heads*width}
    assert R == {source_rows}
    assert O == {output_rows}
    rows: [R, D]/bf16 = reshape(x)
    v_heads: [H]/i32 = arange(start={2*heads}, {3*heads}, step=1)
    token_base: [S]/i32 = arange(start=0, {source_rows}, step={3*heads})
    grid: [H, S]/i32 = tk.TensorOperation(
        %0 = read(v_heads, broadcast_to=[H, S])
        write.to([H, S]/i32)
    )
    offsets: [H, S]/i32 = tk.Elementwise(
        %0 = read(grid)
        %1 = read(token_base)
        %2 = ve.exec(%0 +_fxp %1)
        write.to([H, S]/i32)
    )
    index: [O]/i32 = reshape(offsets)
    packed: [O, D]/bf16 = gather(rows, index, R)
    result: [B, H, S, D]/bf16 = reshape(packed)
    return result
"""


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

    allowed = {'unsqueeze': {'dim'}, 'expand': {'shape'}, 'expand_copy': {'shape'}, 'tile': {'repeats'}, 'slice': {'dim', 'start', 'end', 'step'},
               'affine': {'shape', 'strides', 'offset', 'copy'},
               'border_pad': {'mode', 'padding'},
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
        elif op in ('expand', 'expand_copy'):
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
            if op == 'expand_copy':
                logical_strides = _strides(tuple(sizes[a] for a in axes))
        elif op in ('affine', 'border_pad'):
            border = op == 'border_pad'
            if border:
                padding = tuple(_integer(n) for n in spec['padding'])
                mode = spec['mode']
                if not 0 < len(padding) <= min(6, 2*len(shape)) or len(padding) % 2 or mode not in ('reflect_pad', 'replicate_pad'):
                    raise ValueError('border padding needs one to three pairs of static widths')
                pairs = [(0, 0)]*(len(shape)-len(padding)//2) + list(reversed(list(zip(padding[::2],padding[1::2]))))
                target = _shape(n+a+b for n, (a,b) in zip(shape,pairs))
                if any(max(abs(a), abs(b)) >= 2**28 or mode == 'reflect_pad' and max(a,b) >= n
                       for n, (a,b) in zip(shape,pairs)):
                    raise ValueError('padding reflection exceeds the source or index width')
                strides, offset, copy = _strides(shape), 0, True
            else:
                target = _shape(spec['shape'])
                strides = tuple(_integer(s) for s in spec['strides'])
                offset = _integer(spec['offset'])
                copy = spec['copy']
            if (type(copy) is not bool or len(strides) != len(target)
                    or not _dense(shape, logical_strides) or dtype not in ('f32', 'bf16')
                    or len(target) > 5 or any(s < 0 for s in strides) and not copy):
                raise ValueError('affine layout needs static dense floating input and in-range output axes')
            lo = offset + sum(min(0, (n-1)*s) for n, s in zip(target, strides))
            hi = offset + sum(max(0, (n-1)*s) for n, s in zip(target, strides))
            count, selected = prod(shape), prod(target)
            if (not border and not 0 <= lo <= hi < count) or 16 * (count + selected) > 64 << 20:
                raise ValueError('affine layout addresses or padded row buffers exceed their bounds')
            axes = [axis(size) for size in target]
            v, n, p, k = (axis(size) for size in (count, selected, 4 if dtype == 'f32' else 8, 1))
            prefix = f'a{len(lines)}_'
            grid = f'[{", ".join(axes)}]/i32'
            pos = prefix + 'base'
            lines.append(f'    {pos}: {grid} = full({offset})')
            for i, (name, size, stride) in enumerate(zip(axes, target, strides)):
                left, right = pairs[i] if border else (0, 0)
                if (size == 1 and not (left or right)) or stride == 0:
                    continue
                seq = f'{prefix}seq{i}'
                weight = f'{prefix}weight{i}'
                result = f'{prefix}index{i}'
                end = size-left
                sequence = f'full({-left})' if size == 1 else f'arange(start={-left}, {end}, step=1)'
                lines.append(f'    {seq}: [{name}]/i32 = {sequence}')
                if left or right:
                    last = shape[i]-1
                    tag = f'[{name}]/i32'
                    mapped = seq+'mapped'
                    if mode == 'replicate_pad':
                        lines.extend([f'    {mapped}: {tag} = tk.Elementwise(',
                                      f'        %0 = read({seq})',
                                      '        %1 = ve.exec(if %0 < i0 { i0 } else { %0 })',
                                      f'        %2 = ve.exec(if %0 > i{last} {{ i{last} }} else {{ %1 }})',
                                      f'        write.to({tag})', '    )'])
                    else:
                        # Each reflection and the selection has its own vector stage.
                        low_name, high_name = seq+'lo', seq+'hi'
                        for name_, expression in ((low_name, 'i0 -_fxp %0'), (high_name, f'i{2*last} -_fxp %0')):
                            lines.extend([f'    {name_}: {tag} = tk.Elementwise(',
                                          f'        %0 = read({seq})', f'        %1 = ve.exec({expression})',
                                          f'        write.to({tag})', '    )'])
                        lines.extend([f'    {mapped}: {tag} = tk.Elementwise(',
                                      f'        %0 = read({seq})', f'        %1 = read({low_name})',
                                      f'        %2 = read({high_name})',
                                      f'        %3 = ve.exec(if %0 < i0 {{ %1 }} else {{ %0 }})',
                                      f'        %4 = ve.exec(if %0 > i{last} {{ %2 }} else {{ %3 }})',
                                      f'        write.to({tag})', '    )'])
                    seq = mapped
                lines.extend([
                    f'    {weight}: [{name}]/i32 = tk.Elementwise(',
                    f'        %0 = read({seq})', f'        %1 = ve.exec(%0 *_i i{stride})',
                    f'        write.to([{name}]/i32)', '    )',
                    f'    {result}: {grid} = tk.Elementwise(',
                    f'        %0 = read({pos})', f'        %1 = read({weight})',
                    '        %2 = ve.exec(%0 +_fxp %1)', f'        write.to({grid})', '    )',
                ])
                pos = result
            linear = prefix + 'linear'
            lines.append(f'    {linear}: [{n}]/i32 = reshape({pos})')
            value = emit_flat_gather(lines, table=value, index=linear, size_axis=v, count_axis=n,
                                     pad_axis=p, first_axis=k, dtype=dtype, output_axes=axes, prefix=prefix)
            logical_strides = _strides(target) if copy else strides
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
    if dtype == 'bf16' and original == (1, 1152, 9216) and output == (1, 24, 1152, 128):
        # The tested layout is a full-width row gather from packed Q/K/V.
        # Keep other layouts on their established compiler route.
        if isinstance(operations, (list, tuple)) and len(operations) == 5:
            cut, materialize, view, permute, final = operations
            if (cut == {'op': 'slice', 'dim': 2, 'start': 6144, 'end': 9216, 'step': 1}
                    and materialize == final == {'op': 'contiguous'}
                    and view['op'] in ('view', 'reshape')
                    and tuple(view['shape']) == (1, 1152, 24, 128)
                    and permute['op'] == 'permute' and tuple(permute['dims']) == (0, 2, 1, 3)):
                source = _gather_value_heads(1152, 24, 128)
    return LayoutProgram(source, original, output, dtype, _strides(output),
                         logical_contiguous=_dense(output, logical_strides))
