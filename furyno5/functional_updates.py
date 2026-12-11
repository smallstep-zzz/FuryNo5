"""Static functional updates as public TCL slices and concatenation.

The result is a dense value. Input mutation, storage aliases, broadcasting and
implicit dtype conversion are outside this ordinary inference contract.
"""
from dataclasses import dataclass
from math import prod

from .tcl_layout import _dense, _dim, _integer, _shape, _strides
from .static_slices import normalize_slice


TARGETS = {'aten.select_scatter.default': 'select_scatter',
           'aten.slice_scatter.default': 'slice_scatter',
           'aten.copy.default': 'copy'}
_DTYPES = {'bfloat16': 'bf16', 'float32': 'f32'}


@dataclass(frozen=True)
class FunctionalUpdateProgram:
    dsl: str
    shape: tuple
    dtype: str
    output_stride: tuple
    storage_contract: str = 'dense_value_only; no_input_mutation; aliasing_not_preserved'


def _spec(spec):
    if not isinstance(spec, dict) or not {'shape', 'stride', 'dtype'} <= spec.keys():
        raise ValueError('functional update needs shape/dtype/stride metadata')
    shape = _shape(spec['shape'])
    strides = tuple(_integer(x) for x in spec['stride'])
    if not 1 <= len(shape) <= 5 or len(strides) != len(shape):
        raise ValueError('functional update requires static rank 1..5 and matching strides')
    if any(s < 0 for s in strides) or not _dense(shape, strides):
        raise ValueError('functional update needs dense inputs; pack views explicitly')
    if spec['dtype'] not in _DTYPES:
        raise ValueError('functional update supports matching BF16/FP32 dtypes only')
    if (spec.get('alias') is not None or spec.get('mutation', 'read_only') != 'read_only'
            or spec.get('offset', 0) != 0):
        raise ValueError('functional update does not qualify aliases, mutation or storage offsets')
    return shape


def build_functional_update(operation, specs, attrs=None):
    """Build value-only copy, select_scatter or bounded positive-step slice_scatter.

    Destination and source are ordered tensor inputs; copy returns the source
    values with exactly the destination shape/dtype. Scatter requires the exact
    selected shape. Attributes are static PyTorch dimensions/indices/bounds.
    """
    attrs = {} if attrs is None else attrs
    allowed = {'copy': {'non_blocking'}, 'select_scatter': {'dim', 'index'},
               'slice_scatter': {'dim', 'start', 'end', 'step'}}
    if (operation not in allowed or not isinstance(attrs, dict) or len(specs) != 2
            or set(attrs) - allowed[operation]):
        raise ValueError('unsupported functional update operation/arity/attributes')
    shapes = [_spec(s) for s in specs]
    shape, source_shape = shapes
    dtype = specs[0]['dtype']
    if specs[1]['dtype'] != dtype:
        raise ValueError('functional update requires matching dtype without implicit conversion')
    if sum(prod(s) * 4 for s in shapes) + prod(shape) * 4 > 128 << 20:
        raise ValueError('functional update working-set budget exceeds 128 MiB')
    geometry = None
    if operation == 'copy':
        if attrs.get('non_blocking', False) is not False:
            raise ValueError('asynchronous functional copy is not qualified')
        expected = shape
    else:
        if operation == 'select_scatter' and not {'dim', 'index'} <= attrs.keys():
            raise ValueError('select_scatter requires static dim and index')
        dim = _dim(attrs.get('dim', 0), len(shape))
        if operation == 'select_scatter':
            index = _integer(attrs['index'])
            if not -shape[dim] <= index < shape[dim]:
                raise ValueError('select_scatter index out of range')
            start = index % shape[dim]
            end = start + 1
            expected = shape[:dim] + shape[dim+1:]
        else:
            step = _integer(attrs.get('step', 1))
            geometry = normalize_slice(shape[dim], attrs.get('start'), attrs.get('end'), step)
            start, end = geometry.start, geometry.stop
            if not geometry.count:
                raise ValueError('empty functional scatter sources are not qualified')
            expected = shape[:dim] + (geometry.count,) + shape[dim+1:]
            if step != 1:
                if shape[dim] > 128:
                    raise ValueError('positive-step scatter interleave axis exceeds 128 coordinates')
                if sum(prod(s) * 4 for s in shapes) + prod(shape) * 8 > 128 << 20:
                    raise ValueError('functional update interleave working-set budget exceeds 128 MiB')
    if source_shape != expected:
        raise ValueError('functional update source shape must match exactly; broadcasting is not qualified')

    sizes = {f'A{i}': n for i, n in enumerate(shape)}
    target = list(sizes)
    source_axes = list(target)
    lines = []

    def typed(axes):
        return '[' + ', '.join(axes) + ']/' + _DTYPES[dtype]

    if operation == 'copy':
        value = 'p1'
        write_axes = target
    else:
        sizes['U'] = geometry.count if geometry is not None else end-start
        source_axes = target[:dim] + (['U'] if operation == 'slice_scatter' else []) + target[dim+1:]
        # Collapse contiguous prefix/suffix axes without changing element order.
        sizes.update(L=prod(shape[:dim]), D=shape[dim], R=prod(shape[dim+1:]))
        write_axes = ['L', 'D', 'R']
        lines += [f'    base: {typed(write_axes)} = reshape(p0)',
                  f'    middle: {typed(["L", "U", "R"])} = reshape(p1)']
        pieces = []
        if geometry is not None and geometry.step != 1:
            sizes['One'] = 1
            for coordinate in range(shape[dim]):
                position = geometry.position(coordinate)
                value, axis, index = ('base', 'D', coordinate) if position is None else ('middle', 'U', position)
                name = f'part{coordinate}'
                lines.append(f'    {name}: {typed(["L", "One", "R"])} = slice({value}, {axis}, {index})')
                pieces.append(name)
        else:
            if start:
                sizes['P'] = start
                axes = ['L', 'P', 'R']
                lines.append(f'    before: {typed(axes)} = slice(base, D, 0)')
                pieces.append('before')
            pieces.append('middle')
            if end < shape[dim]:
                sizes['S'] = shape[dim]-end
                axes = ['L', 'S', 'R']
                lines.append(f'    after: {typed(axes)} = slice(base, D, {end})')
                pieces.append('after')
        if len(pieces) == 1:
            lines.append(f'    updated: {typed(write_axes)} = reshape({pieces[0]})')
        else:
            lines.append(f'    updated: {typed(write_axes)} = concat([{", ".join(pieces)}])')
        value = 'updated'
    result = 'y' if operation == 'copy' else 'packed_y'
    lines.append(f'    {result}: {typed(write_axes)} = tk.TensorOperation(\n'
                 f'        %0 = read({value})\n'
                 f'        write.to({typed(write_axes)})\n    )')
    if operation != 'copy':
        lines.append(f'    y: {typed(target)} = reshape(packed_y)')
    in_axes = set(target) | set(source_axes)
    parameters = [f'    p0: {typed(target)}', f'    p1: {typed(source_axes)}']
    parameters += [f'    {a}: Axis' for a in sizes if a not in in_axes]
    source = 'def functional_update<' + ', '.join(f'{a}={n}' for a, n in sizes.items()) + '>(\n'
    source += ',\n'.join(parameters) + f'\n) -> {typed(target)}:\n'
    source += ''.join(f'    assert {a} == {n}\n' for a, n in sizes.items())
    source += '\n'.join(lines) + '\n    return y\n'
    return FunctionalUpdateProgram(source, shape, dtype, _strides(shape))


def compile_functional_update(specs, attrs, *, artifact_root):
    from .tcl_compiler import compile_source
    program = build_functional_update(attrs['operation'], specs, attrs.get('attributes'))
    base = {'inputs': [dict(s, name=f'p{i}', kind='user_input', user_index=i) for i, s in enumerate(specs)],
            'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                         'stride': list(program.output_stride)}],
            'source_identity': {'kind': 'public-functional-update-family', 'operation': attrs['operation']},
            'storage_contract': program.storage_contract,
            'tcl_rule': 'static_dense_functional_update_v1'}
    return compile_source(program.dsl, base, artifact_root=artifact_root).contract


def functional_update_request(node):
    """Normalize functional Torch overloads without evaluating tensor values."""
    operation = TARGETS[str(node.target)]
    keys = {'copy': ('non_blocking',), 'select_scatter': ('dim', 'index'),
            'slice_scatter': ('dim', 'start', 'end', 'step')}[operation]
    if not 2 <= len(node.args) <= 2 + len(keys):
        raise ValueError('functional update requires destination/source and static attributes')
    positional = dict(zip(keys, node.args[2:]))
    if positional.keys() & node.kwargs.keys():
        raise ValueError('duplicate functional update attributes')
    return list(node.args[:2]), positional | dict(node.kwargs)
