"""Split large independent FP32 row broadcasts into reusable resident EDFs."""

from math import prod

from .io import digest
from .pointwise_rules import build_pointwise
from .tcl_layout import _strides


def rowwise_geometry(specs, attrs, *, reduction=False):
    if reduction:
        options = attrs.get('attributes', {})
        if (len(specs) != 1 or attrs.get('operation') != 'sum' or
                tuple(options.get('dims') or ()) not in ((-1,), (2,)) or options.get('keepdim') is not True
                or options.get('dtype', 'float32') != 'float32'):
            return None
    else:
        if len(specs) != 2 or attrs.get('operation') not in ('add', 'sub', 'mul'):
            return None
        if attrs.get('attributes', {}) not in ({}, {'alpha': 1}):
            return None
    if any(s['dtype'] != 'float32' or tuple(s['stride']) != _strides(s['shape']) for s in specs):
        return None
    shapes = [tuple(s['shape']) for s in specs]
    main = max(shapes, key=len)
    if len(main) not in (2, 3) or any(not size for size in shapes):
        return None
    if any(s[:-1] != main[:-1] for s in shapes if len(s) != 1):
        return None
    widths = [s[-1] for s in shapes]
    rows, width = prod(main[:-1]), max(widths)
    if any(w not in (1,width) for w in widths):
        return None
    if reduction and len(main) != 3:
        return None
    if not (256 <= width <= 1024 and width % 32 == 0 and 192 <= rows <= 1024):
        return None
    return rows, 1 if reduction else width


def _slice_source(shape, offset, count, padded_count):
    batch, length, width = shape if len(shape)==3 else (1,*shape)
    rows = batch * length
    indices = list(range(offset, offset + count)) + [offset] * (padded_count - count)
    axes = 'B,S,W' if len(shape)==3 else 'S,W'
    batch_binding = f'B={batch}, ' if len(shape)==3 else ''
    batch_assert = f'    assert B == {batch}\n' if len(shape)==3 else ''
    if width == 1:
        # A gather requires a physical row. The broadcast applies only to the
        # small per-row operand and the projection preserves its exact bits.
        wide = '''    scalars: [R]/f32 = reshape(source)
    table: [R,L]/f32 = tk.TensorOperation(
        %0 = read(scalars, broadcast_to=[R,L])
        write.to([R,L]/f32)
    )'''
        selected = '''    selected: [T,L]/f32 = gather(table, rows, R)
    values: [T]/f32 = slice(selected, L, 0)
    output: [T,W]/f32 = reshape(values)'''
    else:
        wide = '    table: [R,W]/f32 = reshape(source)'
        selected = '    output: [T,W]/f32 = gather(table, rows, R)'
    extra = ', L=4' if width == 1 else ''
    param = ', L: Axis' if width == 1 else ''
    guard = '    assert L == 4\n' if width == 1 else ''
    return f'''def row_tile<{batch_binding}S={length}, W={width}, R={rows}, T={padded_count}{extra}>(source: [{axes}]/f32, R: Axis, T: Axis{param}) -> [T,W]/f32:
{batch_assert}    assert S == {length}
    assert W == {width}
    assert R == {rows}
    assert T == {padded_count}
{guard}{wide}
    rows: [T]/i32 = vector({indices})
{selected}
    return output
'''


def compile_rowwise_pointwise(specs, attrs, *, artifact_root, reduction=False):
    from .concat_rules import build_concat
    from .tcl_compiler import compile_source

    rows, width = rowwise_geometry(specs, attrs, reduction=reduction)
    input_names = [f'p{i}' for i in range(len(specs))]
    tensors = {name: dict(spec, kind='user_input') for name, spec in zip(input_names, specs)}
    kernels, steps, contracts = {}, [], {}

    def geometry(shape):
        return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'float32'}

    def stage(kind, args, shape, source):
        output = f'v{len(steps)}'
        output_spec = geometry(shape)
        tensors[output] = dict(output_spec, kind='intermediate')
        bindings = [dict(geometry(tensors[name]['shape']), name=f'p{i}', kind='user_input', user_index=i)
                    for i, name in enumerate(args)]
        base = {'inputs': bindings, 'outputs': [dict(output_spec, name='y')],
                'source_identity': {'kind': kind}, 'tcl_rule': 'fp32_rowwise_pointwise_v1'}
        key = digest({'source': source, 'contract': base})[:24]
        if key not in contracts:
            record = compile_source(source, base, artifact_root=artifact_root).contract
            contracts[key] = record
            kernels[key] = {k: record[k] for k in ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}
        steps.append({'kernel': key, 'inputs': args, 'outputs': [output]})
        return output

    from .tcl_layout import build_layout
    tiles = []
    block = 32
    tile_specs = [geometry((block, s['shape'][-1])) if len(s['shape']) > 1 else s for s in specs]
    if reduction:
        from .reduction_rules import build_reduction
        compute = build_reduction('sum', tile_specs, {'dims': [-1], 'keepdim': True}).dsl
    else:
        compute = build_pointwise(attrs['operation'], tile_specs, attrs.get('attributes')).dsl
    for offset in range(0, rows, block):
        count = min(block, rows - offset)
        args = [stage('pack-rowwise-tile', [name], spec['shape'],
                      _slice_source(tensors[name]['shape'], offset, count, block))
                if len(spec['shape'])>1 else name
                for name, spec in zip(input_names, tile_specs)]
        tile = stage('compute-rowwise-tile', args, (block, width), compute)
        if count != block:
            crop = build_layout((block, width), 'float32', [{'op': 'slice', 'dim': 0,
                                                           'start': 0, 'end': count}]).dsl
            tile = stage('crop-rowwise-tile', [tile], (count, width), crop)
        tiles.append(tile)
    join = build_concat([tensors[t] for t in tiles], {'dim': 0, 'pack_suffix': True})
    joined = stage('join-rowwise-tiles', tiles, join.shape, join.dsl)
    target = (*max((s['shape'] for s in specs),key=len)[:-1], width)
    view = build_layout(join.shape, 'float32', [{'op': 'reshape', 'shape': list(target)}]).dsl
    output = stage('restore-rowwise-shape', [joined], target, view)
    first = next(iter(contracts.values()))
    if any((r['compatibility'], r['compiler_identity']) != (first['compatibility'], first['compiler_identity'])
           for r in contracts.values()):
        raise ValueError('rowwise stages use different SDK or compiler versions')
    return {'compatibility': first['compatibility'], 'compiler_identity': first['compiler_identity'],
            'kernels': kernels, 'tensors': tensors,
            'entries': {'forward': {'inputs': input_names, 'outputs': [output], 'steps': steps,
                                    'state_updates': {}}}}
