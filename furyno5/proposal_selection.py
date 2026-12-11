"""Opt-in exact-shape rank selection with deterministic ties for eval graphs."""

from __future__ import annotations

import operator

from .static_slices import normalize_slice
from .tcl_layout import _dim, _shape, _strides, build_layout

_DTYPES = {'float32', 'bfloat16'}
_MAX_COMPARISONS = 1 << 22
_TIE_POLICY = 'lower source row first; PyTorch topk does not specify tied indices'


def _spec(tensor):
    import torch

    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
            or tensor.device.type != 'cpu' or tensor.requires_grad):
        raise ValueError('rank selection requires strided CPU capture metadata for inference')
    return {'shape': list(_shape(tensor.shape)), 'stride': list(tensor.stride()),
            'dtype': str(tensor.dtype).removeprefix('torch.')}


def _index_geometry(specs, attrs):
    if len(specs) != 1 or set(attrs) != {'k'} or type(attrs['k']) is not int:
        raise ValueError('rank selection requires a static k and a score tensor')
    score = specs[0]
    shape = _shape(score['shape'])
    if (len(shape) != 3 or shape[0] != 1 or score['dtype'] not in _DTYPES
            or tuple(score['stride']) != _strides(shape)):
        raise ValueError('rank selection requires dense batch-one BF16 or FP32 scores')
    _, rows, classes = shape
    k = attrs['k']
    if not 1 <= k <= rows or max(rows * rows, rows * classes) > _MAX_COMPARISONS:
        raise ValueError('rank selection exceeds the bounded comparison budget')
    return rows, classes, k


def _arguments(node, fields, defaults=()):
    if len(node.args) > len(fields):
        raise ValueError('too many rank selection arguments')
    arguments = dict(zip(fields, node.args))
    if set(node.kwargs) & arguments.keys() or set(node.kwargs) - set(fields):
        raise ValueError('unrecognized rank selection arguments')
    arguments.update(node.kwargs)
    arguments = dict(defaults) | arguments
    if arguments.keys() != set(fields):
        raise ValueError('missing rank selection arguments')
    return tuple(arguments[field] for field in fields)


def collect_proposal_indices(graph):
    """Bind one proven bounded int32 index output to every compatible row gather."""
    import torch
    from torch.fx import Node
    from .row_gather import build_row_gather

    aten = torch.ops.aten
    index_records, gather_records, consumed = {}, {}, set()

    def is_op(node, target):
        return isinstance(node, Node) and node.op == 'call_function' and node.target == target

    def spec(node):
        return _spec(node.meta.get('val') if isinstance(node, Node) else None)

    def projection(node, position, operation):
        if not is_op(node, operator.getitem):
            raise ValueError('rank selection requires a tuple projection')
        pair, index = _arguments(node, ('input', 'index'))
        if not is_op(pair, operation) or type(index) is not int or index != position:
            raise ValueError('rank selection requires the exact tuple projection')
        return pair

    def follow_uses(source, upstream, rows, k, view_nodes, gathers):
        for user in source.users:
            if is_op(user, aten.slice.Tensor):
                _, dim, start, end, step = _arguments(
                    user, ('self', 'dim', 'start', 'end', 'step'),
                    {'dim': 0, 'start': None, 'end': None, 'step': 1})
                shape = (1, k)
                axis = _dim(dim, 2)
                geometry = normalize_slice(shape[axis], start, end, step)
                if (geometry.start, geometry.stop, geometry.step) != (0, shape[axis], 1):
                    raise ValueError('only full index slices can be bypassed')
                if spec(user) != spec(source):
                    raise ValueError('index view would change the original ABI')
                follow_uses(user, upstream, rows, k, view_nodes, gathers)
                view_nodes.add(user)
                continue
            if not is_op(user, aten.unsqueeze.default):
                raise ValueError('index result is used outside row gathers')
            _, axis = _arguments(user, ('self', 'dim'))
            if _dim(axis, 3) != 2 or spec(user)['shape'] != [1, k, 1] or not user.users:
                raise ValueError('expected a trailing singleton index axis')
            for expanded in user.users:
                if not is_op(expanded, aten.expand.default) or not expanded.users:
                    raise ValueError('index must expand only across table columns')
                _, sizes, implicit = _arguments(expanded, ('self', 'size', 'implicit'),
                                               {'implicit': False})
                for gather in expanded.users:
                    if not is_op(gather, aten.gather.default):
                        raise ValueError('index result is used outside row gathers')
                    table, axis, index, sparse = _arguments(gather, ('self', 'dim', 'index', 'sparse_grad'),
                                                             {'sparse_grad': False})
                    table_spec = spec(table)
                    if (index is not expanded or _dim(axis, 3) != 1 or sparse is not False
                            or implicit is not False or table_spec['shape'][:2] != [1, rows]
                            or len(table_spec['shape']) != 3):
                        raise ValueError('rank selection requires a batch-one table with the same row count')
                    cols = table_spec['shape'][-1]
                    expected = (1, k, cols)
                    expanded_spec = spec(expanded)
                    if (not isinstance(sizes, (list, tuple)) or len(sizes) != 3
                            or any(type(size) is not int or size not in (-1, actual)
                                   for size, actual in zip(sizes[:-1], expected[:-1]))
                            or type(sizes[-1]) is not int or sizes[-1] != cols
                            or expanded_spec['shape'] != list(expected)
                            or expanded_spec['dtype'] != 'int64'
                            or (cols > 1 and expanded_spec['stride'][-1] != 0)):
                        raise ValueError('rank selection must share one index per row across all columns')
                    index_spec = spec(upstream) | {'dtype': 'int32'}
                    program = build_row_gather([table_spec, index_spec], {})
                    if spec(gather) != {'shape': list(program.shape), 'dtype': program.dtype,
                                        'stride': list(program.output_stride)}:
                        raise ValueError('rank selection gather differs from its captured output ABI')
                    gathers[gather] = ([table, upstream], {})
                view_nodes.add(expanded)
            view_nodes.add(user)

    for indices in graph.nodes:
        if not is_op(indices, operator.getitem) or not indices.users:
            continue
        try:
            topk = projection(indices, 1, aten.topk.default)
            values, k, axis, largest, sorted_ = _arguments(
                topk, ('self', 'k', 'dim', 'largest', 'sorted'),
                {'dim': -1, 'largest': True, 'sorted': True})
            maximum = projection(values, 0, aten.max.dim)
            scores, max_axis, keepdim = _arguments(maximum, ('self', 'dim', 'keepdim'), {'keepdim': False})
            if (largest is not True or sorted_ is not True or keepdim is not False
                    or _dim(axis, 2) != 1 or _dim(max_axis, 3) != 2):
                continue
            score_spec = spec(scores)
            rows, _, k = _index_geometry([score_spec], {'k': k})
            if (spec(indices) != {'shape': [1, k], 'stride': [k, 1], 'dtype': 'int64'}
                    or spec(values) != {'shape': [1, rows], 'stride': [rows, 1], 'dtype': score_spec['dtype']}):
                continue
            region = {maximum, values, topk}
            for pair in (maximum, topk):
                region.update(user for user in pair.users if not user.users and is_op(user, operator.getitem))
            if any(set(node.users) - region - {indices} for node in region):
                continue
            gathers = {}
            follow_uses(indices, indices, rows, k, region, gathers)
            if not gathers or region & consumed or gathers.keys() & gather_records.keys():
                continue
        except (TypeError, ValueError):
            continue
        index_records[indices] = ([scores], {'k': k})
        gather_records.update(gathers)
        consumed.update(region)
    return index_records, gather_records, consumed


def _proposal_source(stage, score_dtype, rows, *, classes=0, offset=0, count=0):
    """Build an exact-shape score-key, rank-tile or inverse-rank tile kernel."""
    import furiosa.tcl as tcl

    score_type, raw_type, mask, infinity = ((tcl.f32, tcl.i32, 2147483647, 2139095040)
                                           if score_dtype == 'float32'
                                           else (tcl.bf16, tcl.i16, 32767, 32640))
    op = tcl.operation

    @tcl.tensor_operation
    def magnitude(bits):
        return tcl.commit.typecast(op.bit_andi(bits, mask), tcl.i32)

    @tcl.tensor_operation
    def ordered_bits(bits):
        negative = op.bit_andi(op.shr_arith(bits, 31), mask)
        return tcl.commit.typecast(op.bit_xori(bits, negative), tcl.i32)

    @tcl.tensor_operation
    def zero_key(mag, ordered):
        return tcl.commit.typecast(op.where(mag == 0, 0, ordered), tcl.i32)

    @tcl.tensor_operation
    def nan_key(mag, key):
        return tcl.commit.typecast(op.where(mag > infinity, mask, key), tcl.i32)

    @tcl.tensor_operation
    def widen(value):
        return tcl.commit.typecast(tcl.fetch.typecast(value, tcl.i32), tcl.i32)

    @tcl.tensor_operation
    def maximum(value, Axis):
        return tcl.commit.typecast(op.reduce(value, axes=[Axis], op=tcl.Maxi), tcl.i32)

    @tcl.tensor_operation
    def broadcast(value, A, B):
        return tcl.commit(tcl.fetch.broadcast(value, [A, B]))

    @tcl.tensor_operation
    def high(value):
        return tcl.commit.typecast(op.shr_arith(value, 16), tcl.i32)

    @tcl.tensor_operation
    def low(value):
        return tcl.commit.typecast(op.bit_andi(value, 65535), tcl.i32)

    @tcl.tensor_operation
    def difference(left, right):
        return tcl.commit.typecast(op.subi(left, right), tcl.i32)

    @tcl.tensor_operation
    def tie_order(row_difference):
        return tcl.commit.typecast(op.where(row_difference > 0, 1, 0), tcl.i32)

    @tcl.tensor_operation
    def before(diff, tie):
        return tcl.commit.typecast(op.where(diff < 0, 1, op.where(diff == 0, tie, 0)), tcl.i32)

    @tcl.tensor_operation
    def count_as_float(value):
        return tcl.commit.typecast(op.to_float(value), tcl.f32)

    @tcl.tensor_operation
    def rank_as_integer(value):
        return tcl.commit.typecast(op.to_int(value), tcl.i32)

    @tcl.tensor_operation
    def sum_candidates(value, Axis):
        return tcl.commit.typecast(op.reduce(value, axes=[Axis]), tcl.f32)

    @tcl.tensor_operation
    def locate(rank_difference, row):
        return tcl.commit.typecast(op.where(rank_difference == 0, row, -1), tcl.i32)

    @tcl.kernel
    def keys(scores: score_type[B, I, C], score_type: tcl.ElementType,
             raw_type: tcl.ElementType) -> tcl.i32[I]:
        packed_scores: score_type[I, C] = tcl.reshape(scores)
        inputs: raw_type[I, C] = tcl.transmute(packed_scores)
        bits: tcl.i32[I, C] = widen(inputs)
        mag = magnitude(bits)
        return maximum(nan_key(mag, zero_key(mag, ordered_bits(bits))), Axis=C)

    @tcl.kernel
    def rank(keys: tcl.i32[J], tile: tcl.i32[I], offsets: tcl.i32[I]) -> tcl.i32[I]:
        positions: tcl.i32[J] = tcl.arange(J)
        # Subtracting signed high halves and unsigned low halves independently
        # avoids overflow for arbitrarily distant keys of opposite signs.
        high_matrix: tcl.i32[I, J] = broadcast(high(tile), A=I, B=J)
        low_matrix: tcl.i32[I, J] = broadcast(low(tile), A=I, B=J)
        row_matrix: tcl.i32[I, J] = broadcast(offsets, A=I, B=J)
        tie = tie_order(difference(row_matrix, positions))
        local = before(difference(low_matrix, low(keys)), tie)
        earlier = before(difference(high_matrix, high(keys)), local)
        # 0/1 counts sum exactly in FP32 at the maximum admitted row count.
        return rank_as_integer(sum_candidates(count_as_float(earlier), Axis=J))

    @tcl.kernel
    def invert(ranks: tcl.i32[J], desired: tcl.i32[K]) -> tcl.i32[K]:
        positions: tcl.i32[J] = tcl.arange(J)
        rank_matrix: tcl.i32[K, J] = broadcast(ranks, A=K, B=J)
        row_matrix: tcl.i32[K, J] = broadcast(positions, A=K, B=J)
        locations: tcl.i32[K, J] = locate(difference(rank_matrix, desired), row_matrix)
        return maximum(locations, Axis=J)

    @tcl.kernel
    def offsets(I: tcl.Axis) -> tcl.i32[I]:
        positions: tcl.i32[I] = tcl.arange(offset, offset + count, output_axis=I)
        return positions

    if stage == 'keys':
        kernel, bindings = keys, dict(B=1, I=rows, C=classes, score_type=score_type, raw_type=raw_type)
    elif stage == 'ranks':
        kernel, bindings = rank, dict(J=rows, I=count)
    elif stage == 'inverse':
        kernel, bindings = invert, dict(J=rows, K=count)
    elif stage == 'offsets':
        kernel, bindings = offsets, dict(I=count)
    else:
        raise ValueError(f'unknown proposal stage {stage}')
    return tcl.specialize_kernel(kernel, bindings).dsl


def _selection_contract():
    return {'sorted': True, 'largest': True, 'ties': _TIE_POLICY,
            'scores': 'finite including subnormals, signed zeros compare equal, NaN first, infinities ordered'}


def build_proposal_index_plan(specs, attrs):
    """Prepare a reusable resident plan with fixed-size quadratic score tiles."""
    from hashlib import sha256
    import json

    rows, classes, k = _index_geometry(specs, attrs)
    score_dtype = specs[0]['dtype']
    tensors = {'scores': specs[0] | {'kind': 'user_input'}}
    kernels, steps = {}, []

    def stage(kind, inputs, shape, *, output_dtype='int32', **attrs):
        output = f'v{len(steps)}'
        tensors[output] = {'shape': list(shape), 'stride': list(_strides(shape)),
                           'dtype': output_dtype, 'kind': 'intermediate'}
        signature = {'kind': kind, 'attrs': attrs, 'output': list(shape), 'dtype': output_dtype,
                     'inputs': [{k: tensors[name][k] for k in ('shape', 'dtype', 'stride')}
                                for name in inputs]}
        key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
        kernels.setdefault(key, signature)
        steps.append({'kernel': key, 'inputs': inputs, 'outputs': [output]})
        return output

    def tiled(kind, source, limit, tile):
        parts = []
        for offset in range(0, limit, tile):
            count = min(tile, limit - offset)
            offsets = stage('offsets', [], (count,), offset=offset, count=count)
            inputs = [source, offsets]
            if kind == 'ranks':
                tile_values = stage('slice', [source], (count,), rows=rows, offset=offset, count=count,
                                    dtype='int32')
                inputs = [source, tile_values, offsets]
            parts.append(stage(kind, inputs, (count,), rows=rows, count=count))
        return parts

    def join(parts, shape):
        return stage('join', parts, shape)

    key_parts = []
    for offset in range(0, rows, 64):
        count = min(64, rows - offset)
        score_tile = ('scores' if count == rows else
                      stage('slice', ['scores'], (1, count, classes), output_dtype=score_dtype,
                            rows=rows, offset=offset, count=count, classes=classes, dtype=score_dtype))
        key_parts.append(stage('keys', [score_tile], (count,), rows=count, classes=classes,
                               score_dtype=score_dtype))
    keys = key_parts[0] if len(key_parts) == 1 else join(key_parts, (rows,))
    # Same rank kernel is reused for every full tile. Inverse-rank tiling avoids
    # invoking the compiler on an R×R or R×K comparison matrix.
    rank_tile = 32
    ranks = join(tiled('ranks', keys, rows, rank_tile), (rows,))
    indices = join(tiled('inverse', ranks, k, 64), (1, k))
    return {'tensors': tensors, 'kernels': kernels, 'steps': steps,
            'inputs': ['scores'], 'outputs': [indices]}



def _slice_source(rows, offset, count, dtype, *, classes=0):
    if classes:
        # Packing complete rows with a fixed gather keeps the rank-3 slice out
        # of the SDK path that lowers it into DynamicUnlabeledShape.
        element = {'float32': 'f32', 'bfloat16': 'bf16'}[dtype]
        return f'''def score_slice<B=1, J={rows}, I={count}, C={classes}>(
    p0: [B, J, C]/{element}, I: Axis
) -> [B, I, C]/{element}:
    assert B == 1
    assert J == {rows}
    assert I == {count}
    assert C == {classes}
    table: [J, C]/{element} = reshape(p0)
    indices: [I]/i32 = arange(start={offset}, {offset+count})
    rows: [I, C]/{element} = gather(table, indices, J)
    result: [B, I, C]/{element} = reshape(rows)
    return result
'''
    return build_layout((rows,), dtype, [
        {'op': 'slice', 'dim': 0, 'start': offset, 'end': offset + count}, {'op': 'clone'},
    ]).dsl


def _join_source(shape, inputs):
    import math

    sizes = {f'T{i}': spec['shape'][0] for i, spec in enumerate(inputs)}
    sizes.update(J=math.prod(shape))
    if len(shape) == 2:
        sizes['B'] = 1
    axes = ', '.join(f'{a}={n}' for a, n in sizes.items())
    args = [f'p{i}: [T{i}]/i32' for i in range(len(inputs))]
    args.append('J: Axis')
    if len(shape) == 2:
        args.append('B: Axis')
    output = '[B,J]/i32' if len(shape) == 2 else '[J]/i32'
    asserts = ''.join(f'    assert {a} == {n}\n' for a, n in sizes.items())
    join = f"concat([{', '.join(f'p{i}' for i in range(len(inputs)))}])" if len(inputs) > 1 else 'reshape(p0)'
    return f'''def join<{axes}>({', '.join(args)}) -> {output}:
{asserts}    joined: [J]/i32 = {join}
    packed: [J]/i32 = tk.TensorOperation(
        %0 = read(joined)
        write.to([J]/i32)
    )
    y: {output} = reshape(packed)
    return y
'''


def compile_proposal_index_plan(specs, attrs, *, artifact_root=None):
    """Compile each bounded stage once by its exact metadata and source."""
    from .tcl_compiler import compile_source

    plan = build_proposal_index_plan(specs, attrs)
    kernels, compatibility, compiler = {}, None, None
    for key, spec in plan['kernels'].items():
        kind, inputs, shape = (spec[name] for name in ('kind', 'inputs', 'output'))
        options = dict(spec['attrs'])
        if kind == 'join':
            source = _join_source(shape, inputs)
        elif kind == 'slice':
            source = _slice_source(**options)
        else:
            score_dtype = options.pop('score_dtype', 'float32')
            rows = options.pop('rows', 0)
            source = _proposal_source(kind, score_dtype, rows, **options)
        base = {'inputs': [dict(s, name=f'p{i}', kind='user_input', user_index=i)
                           for i, s in enumerate(inputs)],
                'outputs': [{'name': 'y', 'shape': shape, 'dtype': spec['dtype'],
                             'stride': list(_strides(shape))}],
                'source_identity': {'kind': 'sorted-largest-topk-indices', 'stage': kind},
                'selection_semantics': _selection_contract()}
        contract = compile_source(source, base, artifact_root=artifact_root).contract
        if compatibility is None:
            compatibility, compiler = contract['compatibility'], contract['compiler_identity']
        if (compatibility, compiler) != (contract['compatibility'], contract['compiler_identity']):
            raise ValueError('proposal stages use mixed SDK/compiler versions')
        kernels[key] = {name: contract[name] for name in ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}
        kernels[key]['execution_kind'] = 'static_value_preparation' if kind == 'offsets' else 'npu_compute'
    return {'schema': 'tclmachine.execution-plan.v1',
            'source_metadata': {'architecture': 'SortedLargestTopKIndices'},
            'source_identity': {'kind': 'sorted-largest-topk-indices', 'selection_semantics': _selection_contract()},
            'compatibility': compatibility, 'compiler_identity': compiler,
            'device_config': {'fusion': 8, 'mesh': 'single'}, 'kernels': kernels, 'tensors': plan['tensors'],
            'entries': {'forward': {'inputs': plan['inputs'], 'outputs': plan['outputs'],
                                    'steps': plan['steps'], 'state_updates': {}}}}
