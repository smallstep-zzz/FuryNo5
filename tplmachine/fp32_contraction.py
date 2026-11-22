"""Bounded FP32 contraction using public vector arithmetic, without downcasts.

The existing BF16/DPE route remains separate. This generator keeps both operands,
products and reduction in FP32; hardware/accuracy acceptance is a separate gate.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import prod

from .tcl_layout import _strides


_MAX_WORKING_BYTES = 128 << 20
_MAX_PRODUCTS = 1 << 26


@dataclass(frozen=True)
class ContractionProgram:
    dsl: str
    shape: tuple
    dtype: str = 'float32'
    strategy: str = 'fused'


def _fused_body(typed, target):
    return (f'    y: {typed(target)} = tk.EinsumByVe(\n'
            '        %0 = read(p0)\n        %1 = read(p1)\n'
            '        %2 = ve.exec(%0 * %1)\n'
            '        %3 = ve.exec(+ t[K] %2)\n'
            f'        write.to({typed(target)})\n    )\n    return y\n')


def _materialized_body(typed, batch, target):
    """Keep small irregular geometry out of the SDK fused adder-tree planner."""
    expanded=target+['K'];transposed=batch+['N','K']
    return (f'    right: {typed(transposed)} = tk.TensorOperation(\n'
            f'        %0 = read(p1)\n        write.to({typed(transposed)})\n    )\n'
            f'    left_full: {typed(expanded)} = tk.TensorOperation(\n'
            f'        %0 = read(p0, broadcast_to=[{", ".join(expanded)}])\n'
            f'        write.to({typed(expanded)})\n    )\n'
            f'    right_full: {typed(expanded)} = tk.TensorOperation(\n'
            f'        %0 = read(right, broadcast_to=[{", ".join(expanded)}])\n'
            f'        write.to({typed(expanded)})\n    )\n'
            f'    products: {typed(expanded)} = tk.Elementwise(\n'
            '        %0 = read(left_full)\n        %1 = read(right_full)\n'
            '        %2 = ve.exec(%0 * %1)\n'
            f'        write.to({typed(expanded)})\n    )\n'
            f'    y: {typed(target)} = tk.ReduceByVe(\n'
            '        %0 = read(products)\n        %1 = ve.exec(+ t[K] %0)\n'
            f'        write.to({typed(target)})\n    )\n    return y\n')


def build_fp32_contraction(specs, attrs=None, *, working_set_bytes=_MAX_WORKING_BYTES):
    attrs={} if attrs is None else attrs
    if not isinstance(attrs,dict) or set(attrs)-{'strategy'} or attrs.get('strategy','auto') not in ('auto','fused','materialized'):
        raise ValueError('FP32 vector contraction requires a qualified strategy')
    if not isinstance(specs, (list, tuple)) or len(specs) != 2:
        raise ValueError('FP32 contraction requires two tensor specifications')
    shapes = []
    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError('FP32 contraction requires tensor metadata dictionaries')
        shape, stride = spec.get('shape', ()), spec.get('stride', ())
        if (spec.get('dtype') != 'float32' or not isinstance(shape,(list,tuple)) or not 2 <= len(shape) <= 5
                or any(type(n) is not int or n < 1 for n in shape)
                or not isinstance(stride,(list,tuple)) or len(stride) != len(shape) or any(type(n) is not int for n in stride)
                or any(n != 1 and s != dense for n, s, dense in zip(shape, stride, _strides(shape)))):
            raise ValueError('FP32 vector contraction requires positive dense rank2..5 FP32 inputs')
        shapes.append(tuple(shape))
    left, right = shapes
    if left[:-2] != right[:-2] or left[-1] != right[-2]:
        raise ValueError('FP32 vector contraction requires equal batch prefixes and matching K')
    output = left[:-1] + (right[-1],)
    products = prod(output) * left[-1]
    strategy=attrs.get('strategy','auto')
    if strategy=='auto':strategy='fused' if all(n%8==0 for n in (left[-2],left[-1],right[-1])) else 'materialized'
    working=4*(sum(map(prod,shapes))+prod(output))
    working+=4*products if strategy=='fused' else 4*prod(right)+12*products
    if working > min(working_set_bytes, _MAX_WORKING_BYTES):
        raise ValueError(f'FP32 vector contraction needs {working} virtual working-set bytes; '
                         f'limit is {min(working_set_bytes, _MAX_WORKING_BYTES)}')
    if products > _MAX_PRODUCTS:
        raise ValueError('FP32 vector contraction budget exceeds2**26 products')
    batch = [f'B{i}' for i in range(len(left) - 2)]
    sizes = dict(zip(batch, left[:-2])) | {'M': left[-2], 'K': left[-1], 'N': right[-1]}
    lhs, rhs, target = batch + ['M', 'K'], batch + ['K', 'N'], batch + ['M', 'N']
    typed = lambda axes: '[' + ', '.join(axes) + ']/f32'
    source = 'def vector_contract<' + ', '.join(f'{a}={n}' for a, n in sizes.items()) + '>(\n'
    source += f'    p0: {typed(lhs)},\n    p1: {typed(rhs)}\n) -> {typed(target)}:\n'
    source += ''.join(f'    assert {a} == {n}\n' for a, n in sizes.items())
    source+=_fused_body(typed,target) if strategy=='fused' else _materialized_body(typed,batch,target)
    return ContractionProgram(source, output, strategy=strategy)


def compile_fp32_contraction(specs, attrs=None, *, artifact_root=None):
    from .tcl_compiler import compile_source
    program = build_fp32_contraction(specs, attrs)
    base = {'inputs': [dict(s, name=f'p{i}', kind='user_input', user_index=i) for i, s in enumerate(specs)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': list(_strides(program.shape))}],
            'source_identity': {'kind': 'public-fp32-vector-contraction', 'operation': 'matmul',
                                'input_dtype': 'float32', 'accumulator_dtype': 'float32',
                                'compute_engine': 'vector','strategy':program.strategy},
            'tcl_rule': 'fp32_equal_batch_vector_contraction_v1'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract


def aligned_short_axis(size):
    return 1 << (size - 1).bit_length() if size < 64 else size


def lower_materialized_fp32_contractions(exported):
    """Bound large irregular contractions before the SDK's offset planner.

    Partition independent batches/output rows; keep every original FP32 product.
    Zero-align K for aligned output channels to avoid materialized broadcasts.
    Reduction ordering may change, so prepared-graph/NPU numerical gates remain
    required. Small/fused programs retain their route; model identity is unused.
    """
    import torch
    from torch.fx.node import map_arg
    from .concat_rules import build_concat, join_tiles

    aten, graph, changes = torch.ops.aten, exported.graph, []
    for node in list(graph.nodes):
        if (node.op != 'call_function' or node.target not in
                (aten.mm.default, aten.matmul.default, aten.bmm.default)
                or len(node.args) != 2 or node.kwargs):
            continue
        values = [getattr(n, 'meta', {}).get('val') for n in (*node.args, node)]
        if not all(isinstance(v, torch.Tensor) and v.device.type == 'cpu'
                   and v.dtype == torch.float32 and not v.requires_grad
                   and v.is_contiguous() and 2 <= v.ndim <= 5
                   and all(type(n) is int and n > 0 for n in v.shape) for v in values):
            continue
        a, b, output = values
        specs = [{'shape': list(v.shape), 'stride': list(v.stride()), 'dtype': 'float32'}
                 for v in (a, b)]
        try:
            original = build_fp32_contraction(specs)
        except ValueError:
            continue  # Existing oversized/broadcast rules own these cases.
        if (original.strategy != 'materialized' or prod(output.shape)*a.shape[-1] <= 1 << 20
                or tuple(output.shape) != original.shape):
            continue
        m, k, n, batches = a.shape[-2], a.shape[-1], b.shape[-1], prod(a.shape[:-2])
        width = 32
        padded_k = (k+7)//8*8
        rows = [min(width, m-start) for start in range(0, m, width)]
        # Limit the extra copies to large materialized products. Split irregular
        # output channels into bounded panels instead of padding the full output.
        if n < 8 or n & (n-1):
            if n <= 128 and batches == 1:
                continue
            if n <= 128:
                # One zero-padded panel per batch: an irregular narrow output (e.g. 101x101
                # attention) otherwise reaches tcc as one materialized [B,M,N,K]
                # program that compiles for tens of minutes.
                columns = [n]
            elif prod(output.shape)*k <= 1 << 22:
                continue
            else:
                columns = [min(128, n-start) for start in range(0, n, 128)]
        else:
            columns = [n]
        extents = [max(8, 1 << (size-1).bit_length()) for size in columns]
        if (batches * len(rows) * len(columns) > 256
                or max(prod(v.shape)*4 for v in values) > 64 << 20):
            continue

        def spec(shape):
            return {'shape': shape, 'stride': _strides(shape), 'dtype': 'float32'}

        try:
            for extent in set(extents):
                build_fp32_contraction([spec((width,padded_k)), spec((padded_k,extent))])

            def admit(parts, axis):
                return build_concat([spec(s) for s in parts], {'dim': axis}).shape

            for size in set(rows):
                join_tiles([(size,cols) for cols in columns], lambda parts: admit(parts, 1))
            join_tiles([(size,n) for size in rows], lambda parts: admit(parts, 0))
            join_tiles([(m,n)]*batches, lambda parts: admit(parts, 0))
        except ValueError:
            continue

        def emit(op, *args, **kwargs):
            val = op(*map_arg(args, lambda arg: arg.meta['val']), **kwargs)
            inserted = graph.call_function(op, args, kwargs)
            inserted.meta = {key: val for key, val in node.meta.items() if key not in ('val','tensor_meta')}
            inserted.meta['val'] = val
            return inserted

        with graph.inserting_before(node):
            left = emit(aten.view.default, node.args[0], [batches,m,k])
            right = emit(aten.view.default, node.args[1], [batches,k,n])
            outputs = []
            for index in range(batches):
                lhs = emit(aten.select.int, left, 0, index)
                rhs = emit(aten.select.int, right, 0, index)
                panels = []
                col_start = 0
                for cols, extent in zip(columns, extents):
                    panel = rhs
                    if cols != n:
                        panel = emit(aten.slice.Tensor, rhs, 1, col_start, col_start+cols)
                    if padded_k != k or cols != extent:
                        panel = emit(aten.constant_pad_nd.default, panel, [0,extent-cols,0,padded_k-k], 0.)
                    elif cols != n:
                        panel = emit(aten.clone.default, panel, memory_format=torch.contiguous_format)
                    panels.append(panel)
                    col_start += cols
                slabs, start = [], 0
                for size in rows:
                    tile = emit(aten.slice.Tensor, lhs, 0, start, start+size)
                    if size < width or padded_k != k:
                        tile = emit(aten.constant_pad_nd.default, tile, [0,padded_k-k,0,width-size], 0.)
                    chunks = []
                    for cols, extent, panel in zip(columns, extents, panels):
                        out = emit(aten.mm.default, tile, panel)
                        if size < width:
                            out = emit(aten.slice.Tensor, out, 0, 0, size)
                        if cols != extent:
                            out = emit(aten.slice.Tensor, out, 1, 0, cols)
                            out = emit(aten.clone.default, out, memory_format=torch.contiguous_format)
                        chunks.append(out)
                    slabs.append(join_tiles(chunks, lambda parts: emit(aten.cat.default, parts, 1)))
                    start += size
                outputs.append(join_tiles(slabs, lambda parts: emit(aten.cat.default, parts, 0)))
            result = join_tiles(outputs, lambda parts: emit(aten.cat.default, parts, 0))
            result = emit(aten.view.default, result, list(output.shape))
        node.target, node.args, node.kwargs = result.target, result.args, result.kwargs
        graph.erase_node(result)
        changes.append({'node': node.name, 'input_shapes': [list(a.shape),list(b.shape)],
                        'batch_count': batches, 'row_tiles': rows, 'padded_rows': width,
                        'reduction_size': k, 'padded_reduction_size': padded_k,
                        'column_tiles': columns, 'padded_column_tiles': extents,
                        'reason': 'bounded_materialized_fp32'})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes


def lower_oversized_fp32_batches(exported):
    """Split a batch or output axis while preserving every dot's K."""
    import torch
    from torch.fx.node import map_arg

    from .concat_rules import build_concat

    aten = torch.ops.aten
    graph = exported.graph
    changes = []
    for node in list(graph.nodes):
        if (node.target not in (aten.matmul.default, aten.bmm.default)
                or node.op != 'call_function' or len(node.args) != 2 or node.kwargs):
            continue
        left, right = node.args
        operands = [getattr(v, 'meta', {}).get('val') for v in (left, right)]
        output = node.meta.get('val')
        if not all(isinstance(v, torch.Tensor) and v.device.type == 'cpu' and v.is_contiguous()
                   and v.dtype == torch.float32 and not v.requires_grad and 3 <= v.ndim <= 5
                   and all(type(n) is int and n > 0 for n in v.shape)
                   for v in (*operands, output)):
            continue
        a, b = (list(v.shape) for v in operands)
        if (a[:-2] != b[:-2] or a[-1] != b[-2] or list(output.shape) != a[:-1] + [b[-1]]
                or any(prod(shape)*4 > 64 << 20 for shape in (a, b, output.shape))):
            continue

        def contraction(shapes):
            return build_fp32_contraction([{'shape':s, 'stride':_strides(s), 'dtype':'float32'} for s in shapes])

        try:
            contraction((a,b))
        except ValueError:
            pass
        else:
            continue
        tiles = None
        geometries = [(i, (0, 1), a[i]) for i in range(len(a)-2) if a[i] > 1]
        geometries += [(len(a)-2, (0,), a[-2]), (len(b)-1, (1,), b[-1])]
        for axis, sliced, width in geometries:
            chunks = (16, 8, 4, 2, 1) if len(sliced) == 2 else (512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
            for chunk in chunks:
                if chunk >= width or (width + chunk - 1) // chunk > 64:
                    continue
                candidate = [min(chunk, width-start) for start in range(0, width, chunk)]
                try:
                    for size in set(candidate):
                        contraction([shape[:axis]+[size]+shape[axis+1:] if i in sliced else shape
                                     for i, shape in enumerate((a, b))])
                    specs = []
                    for size in candidate:
                        tile_shape = list(output.shape)
                        tile_shape[axis] = size
                        specs.append({'shape':tile_shape, 'stride':_strides(tile_shape), 'dtype':'float32'})
                    build_concat(specs, {'dim':axis})
                except ValueError:
                    continue
                tiles = candidate
                break
            if tiles is not None:
                break
        if tiles is None:
            continue
        def emit(op, *args, **kwargs):
            val = op(*map_arg(args, lambda v: v.meta['val']), **kwargs)
            inserted = graph.call_function(op, args, kwargs)
            inserted.meta = {k:v for k,v in node.meta.items() if k not in ('val','tensor_meta')}
            inserted.meta['val'] = val
            return inserted

        with graph.inserting_before(node):
            parts = []
            start = 0
            for size in tiles:
                pair = [emit(aten.clone.default,emit(aten.slice.Tensor,operand,axis,start,start+size),
                             memory_format=torch.contiguous_format) if i in sliced else operand
                        for i,operand in enumerate((left, right))]
                parts.append(emit(node.target, *pair))
                start += size
        node.target, node.args = aten.cat.default, (parts, axis)
        changes.append({'node':node.name,'axis':axis,'tiles':tiles})
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes


@lru_cache(maxsize=256)
def _linear_tiles(rows, features, channels, working_set_bytes):
    """Choose bounded rows and channels while keeping each complete reduction."""
    from .concat_rules import build_concat, join_tiles

    def spec(shape):
        return {'shape': shape, 'stride': _strides(shape), 'dtype': 'float32'}

    def contraction(m, n):
        return build_fp32_contraction([spec((m, features)), spec((features, n))],
                                      working_set_bytes=working_set_bytes)

    def tile_contraction(m, n):
        return contraction(m, _linear_channel_extent(n))

    def admit_join(sizes, dim, fixed):
        def combine(parts):
            shapes = [(size, fixed) if dim == 0 else (fixed, size) for size in parts]
            build_concat([spec(shape) for shape in shapes], {'dim': dim})
            return sum(parts)
        return join_tiles(sizes, combine)

    def partition(size, width):
        full, tail = divmod(size, width)
        return (width,) * full + ((tail,) if tail else ())

    try:
        tile_contraction(rows, channels)
    except ValueError:
        pass
    else:
        return (rows,), (channels,)

    if rows >= 192 and features >= 256 and features % 8 == channels % 8 == 0:
        row_tiles = partition(rows, 64)
        if len(row_tiles) <= 64 and max(rows * features, rows * channels, features * channels) * 4 <= 64 << 20:
            try:
                tile_contraction(64, channels)
                admit_join(row_tiles, 0, channels)
                return row_tiles, (channels,), 64
            except ValueError:
                pass

    # Preserve the existing output-only recipe for shapes it already admits.
    padded_rows = aligned_short_axis(rows)
    if features * channels * 4 <= 64 << 20:
        for width in (128, 64, 32, 16, 8):
            if width >= channels or channels > width * 64:
                continue
            sizes = partition(channels, width)
            try:
                for size in set(sizes):
                    tile_contraction(padded_rows, size)
                admit_join(sizes, 1, padded_rows)
            except ValueError:
                continue
            return (rows,), sizes

    def widths(size):
        largest = 1 << (size.bit_length() - 1)
        return (size, *(largest >> shift for shift in range(largest.bit_length())
                         if 0 < largest >> shift < size))

    # Bound the dense edges as well as the work inside each contraction.
    if max(rows * features, channels * features, rows * channels) * 4 > 128 << 20:
        return None
    best = None
    for height in widths(rows):
        row_count = (rows + height - 1) // height
        if row_count > 128:
            break
        row_tiles = partition(rows, height)
        for width in widths(channels):
            channel_count = (channels + width - 1) // width
            if channel_count > 128 or row_count * channel_count > 4096:
                break
            score = (row_count * channel_count, row_count, channel_count)
            if best is not None and score >= best[0]:
                continue
            channel_tiles = partition(channels, width)
            try:
                for actual_rows in set(row_tiles):
                    padded_rows = aligned_short_axis(actual_rows) if row_count > 1 or channel_count > 1 else actual_rows
                    for columns in set(channel_tiles):
                        tile_contraction(padded_rows, columns)
                    if channel_count > 1:
                        admit_join(channel_tiles, 1, padded_rows)
                if row_count > 1:
                    admit_join(row_tiles, 0, channels)
            except ValueError:
                continue
            best = score, row_tiles, channel_tiles
    return best[1:] if best is not None else None


def _linear_channel_extent(channels):
    # RNGD's fused adder tree can reject eight-aligned partial channel panels.
    # Short irregular tails keep their existing materialized path.
    return 1 << (channels - 1).bit_length() if channels >= 8 and channels % 8 == 0 else channels


def lower_fp32_linears(exported, *, working_set_bytes=_MAX_WORKING_BYTES):
    """Express bounded dense FP32 affine inference with the existing plan rules."""
    import torch
    from torch.fx import Node
    from torch.fx.node import map_arg

    from .concat_rules import join_tiles

    aten = torch.ops.aten
    graph = exported.graph
    changes = []
    for node in list(graph.nodes):
        if (node.op != 'call_function' or node.target != aten.linear.default or
                node.kwargs or len(node.args) not in (2, 3)):
            continue
        left, weight = node.args[:2]
        bias = node.args[2] if len(node.args) == 3 else None
        operands = (left, weight) if bias is None else (left, weight, bias)
        if not all(isinstance(n, Node) for n in operands):
            continue
        metadata = [n.meta.get('val') for n in (*operands, node)]
        if not all(isinstance(v, torch.Tensor) and v.dtype == torch.float32
                   and v.device.type == 'cpu' and v.layout == torch.strided
                   and not v.requires_grad and v.is_contiguous()
                   and all(type(size) is int and size > 0 for size in v.shape)
                   for v in metadata):
            continue
        x, w = metadata[:2]
        output = metadata[-1]
        if (not 1 <= x.ndim <= 5 or w.ndim != 2 or x.shape[-1] != w.shape[1]
                or (bias is not None and metadata[2].shape != (w.shape[0],))
                or tuple(output.shape) != (*x.shape[:-1], w.shape[0])):
            continue
        m, k, n = prod(x.shape[:-1]), x.shape[-1], w.shape[0]
        plan = _linear_tiles(m, k, n, working_set_bytes)
        if plan is None:
            continue
        row_tiles, channel_tiles = plan[:2]
        fixed_row_tile = plan[2] if len(plan) == 3 else None

        inserted = []

        def emit(op, *args, **kwargs):
            value = op(*map_arg(args, lambda arg: arg.meta['val']), **kwargs)
            intermediate = graph.call_function(op, args, kwargs)
            intermediate.meta = {k: v for k, v in node.meta.items() if k not in ('val', 'tensor_meta')}
            intermediate.meta['val'] = value
            inserted.append(intermediate)
            return intermediate

        with graph.inserting_before(node):
            flat = left if x.ndim == 2 else emit(aten.view.default, left, [m, k])
            transposed = []
            start = 0
            for size in channel_tiles:
                tile = weight if size == n else emit(aten.slice.Tensor, weight, 0, start, start+size)
                extent = _linear_channel_extent(size)
                if extent != size:
                    tile = emit(aten.constant_pad_nd.default, tile, [0, 0, 0, extent-size], 0.)
                rhs = emit(aten.transpose.int, tile, 0, 1)
                transposed.append(emit(aten.clone.default, rhs, memory_format=torch.contiguous_format))
                start += size
            slabs = []
            start = 0
            for size in row_tiles:
                lhs = flat if size == m else emit(aten.slice.Tensor, flat, 0, start, start+size)
                padded = fixed_row_tile or (aligned_short_axis(size) if len(row_tiles) > 1 or len(channel_tiles) > 1 else size)
                if padded != size:
                    lhs = emit(aten.constant_pad_nd.default, lhs, [0, 0, 0, padded-size], 0.)
                chunks = []
                for columns, rhs in zip(channel_tiles, transposed):
                    chunk = emit(aten.mm.default, lhs, rhs)
                    if chunk.meta['val'].shape[-1] != columns:
                        chunk = emit(aten.slice.Tensor, chunk, 1, 0, columns)
                        chunk = emit(aten.clone.default, chunk, memory_format=torch.contiguous_format)
                    chunks.append(chunk)
                slab = join_tiles(chunks, lambda parts: emit(aten.cat.default, parts, 1))
                if padded != size:
                    slab = emit(aten.slice.Tensor, slab, 0, 0, size)
                if bias is not None:
                    slab = emit(aten.add.Tensor, slab, bias)
                slabs.append(slab)
                start += size
            result = join_tiles(slabs, lambda parts: emit(aten.cat.default, parts, 0))
            if x.ndim != 2:
                result = emit(aten.view.default, result, list(output.shape))
        if result.meta['val'].stride() != output.stride():
            for intermediate in reversed(inserted):
                graph.erase_node(intermediate)
            continue
        node.target, node.args, node.kwargs = result.target, result.args, result.kwargs
        graph.erase_node(result)
        change = {'node': node.name, 'input': list(x.shape), 'weight': list(w.shape)}
        if len(row_tiles) > 1:
            change.update(row_tiles=list(row_tiles),
                          padded_row_tiles=[fixed_row_tile or aligned_short_axis(size) for size in row_tiles])
        if len(channel_tiles) > 1:
            change['tiles'] = list(channel_tiles)
            if len(row_tiles) == 1:
                change['padded_rows'] = aligned_short_axis(m)
        changes.append(change)
    if changes:
        graph.lint()
        exported.graph_module.recompile()
    return changes
