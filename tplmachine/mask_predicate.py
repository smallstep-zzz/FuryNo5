"""A bounded numeric mask region with no boolean EDF tensors."""
from math import isfinite, prod

from .edf_export import _tensor
from .structured_matrix import DTYPES, StructuredProgram, _encoded_fill, _float_literal
from .tcl_layout import _strides

_COMPARE = {'aten.gt.Scalar': '>', 'aten.ge.Scalar': '>=',
            'aten.lt.Scalar': '<', 'aten.le.Scalar': '<=',
            'aten.eq.Scalar': '==', 'aten.ne.Scalar': '!='}
_TENSOR_COMPARE = {target.replace('.Scalar', '.Tensor'): op for target, op in _COMPARE.items()}
_BINARY = {'aten.__and__.Tensor': 'and', 'aten.logical_and.default': 'and',
           'aten.__or__.Tensor': 'or', 'aten.logical_or.default': 'or'}
_NOT = {'aten.bitwise_not.default', 'aten.logical_not.default'}
_MAX_STEPS = 32


def _geometry(spec, dtype):
    shape = tuple(spec['shape'])
    if (spec['dtype'] not in dtype or not 1 <= len(shape) <= 5
            or any(type(n) is not int or n < 1 for n in shape)
            or len(spec['stride']) != len(shape)
            or any(type(s) is not int or (n != 1 and s != d)
                   for n, s, d in zip(shape, spec['stride'], _strides(shape)))):
        raise ValueError('mask region needs dense positive static tensor boundaries')
    return shape


def mask_predicate_request(node, *, static_provenance=None):
    """Convert the proven bool subtree to bounded, serializable numeric steps."""
    import torch
    from torch.fx import Node

    if str(node.target) != 'aten.masked_fill.Scalar' or len(node.args) != 3 or node.kwargs:
        raise ValueError('mask region needs a positional masked_fill.Scalar sink')
    values, mask, fill = node.args
    if not isinstance(values, Node):
        raise ValueError('mask region needs a tensor value input')
    operands = [values]
    predicates = {}
    steps = []
    static_provenance = static_provenance or {}

    def predicate(value, depth=0):
        if not isinstance(value, Node) or value.op != 'call_function':
            raise ValueError('mask region cannot bind a boolean EDF input')
        if value in predicates:
            return predicates[value]
        if depth >= _MAX_STEPS or len(steps) >= _MAX_STEPS:
            raise ValueError('mask graph exceeds its bounded region size')
        target, args = str(value.target), value.args
        known = static_provenance.get(value.name, {})
        if type(known.get('literal_bool')) is bool and known.get('buffer_dependencies') == []:
            metadata = value.meta.get('val')
            if (not isinstance(metadata, torch.Tensor) or metadata.dtype != torch.bool
                    or list(metadata.shape) != known.get('shape')):
                raise ValueError('static mask literal differs from captured metadata')
            shape = tuple(metadata.shape)
            step = {'op': 'literal', 'value': known['literal_bool']}
            index = len(steps)
            predicates[value] = index
            steps.append(step | {'shape': list(shape)})
            return index
        shape = _geometry(_tensor(value.meta.get('val'), value.name), ('bool',))
        if target in _COMPARE and len(args) == 2 and not value.kwargs and isinstance(args[0], Node):
            operand = args[0]
            scalar = args[1]
            metadata = operand.meta.get('val')
            if (type(scalar) not in (int, float) or not isinstance(metadata, torch.Tensor)
                    or metadata.dtype not in (torch.float32, torch.bfloat16)
                    or not -3.4028234663852886e38 <= scalar <= 3.4028234663852886e38):
                raise ValueError('predicate comparison needs a bounded finite floating scalar')
            # Wrapped Python scalars in aten comparisons take the tensor dtype.
            # Materialize only that one immediate, with Torch rounding.
            scalar = torch.scalar_tensor(scalar, dtype=metadata.dtype, device='cpu').item()
            if not isfinite(scalar):
                raise ValueError('predicate comparison scalar rounds outside the tensor dtype')
            if operand not in operands:
                operands.append(operand)
            step = {'op': 'compare', 'input': operands.index(operand),
                    'condition': _COMPARE[target], 'scalar': scalar}
        elif target in _TENSOR_COMPARE and len(args) == 2 and not value.kwargs:
            if any(not isinstance(arg, Node) or not isinstance(arg.meta.get('val'), torch.Tensor)
                   for arg in args):
                raise ValueError('predicate comparison requires two tensor operands')
            indices = []
            for arg in args:
                if arg not in operands:
                    operands.append(arg)
                indices.append(operands.index(arg))
            step = {'op': 'compare_tensor', 'inputs': indices, 'condition': _TENSOR_COMPARE[target]}
        elif target in _BINARY and len(args) == 2 and not value.kwargs:
            step = {'op': _BINARY[target], 'args': [predicate(x, depth+1) for x in args]}
        elif target in _NOT and len(args) == 1 and not value.kwargs:
            step = {'op': 'not', 'args': [predicate(args[0], depth+1)]}
        elif (target == 'aten.all.dim' and 2 <= len(args) <= 3 and set(value.kwargs) <= {'keepdim'}
              and (len(args) == 2 or 'keepdim' not in value.kwargs)):
            keep = args[2] if len(args) == 3 else value.kwargs.get('keepdim', False)
            step = {'op': 'all', 'args': [predicate(args[0], depth+1)], 'dim': args[1], 'keepdim': keep}
        else:
            raise ValueError('unqualified dynamic predicate operation')
        step['shape'] = list(shape)
        index = len(steps)
        predicates[value] = index
        steps.append(step)
        return index

    index = predicate(mask)
    attrs = {'steps': steps, 'predicate': index, 'value': _encoded_fill(fill)}
    program = build_mask_predicate([_tensor(v.meta.get('val'), v.name) for v in operands], attrs)
    result = _tensor(node.meta.get('val'), node.name)
    if tuple(result['shape']) != program.shape or result['dtype'] != program.dtype:
        raise ValueError('dynamic masked fill differs from the captured output')
    return operands, attrs, set(predicates)


def collect_mask_predicates(graph, claimed=(), *, static_provenance=None):
    """Claim only bool DAGs consumed entirely by accepted numeric regions."""
    from .edf_export import EDFExportError

    candidates = {}
    for node in graph.nodes:
        if node in claimed or node.op != 'call_function' or str(node.target) != 'aten.masked_fill.Scalar':
            continue
        try:
            candidates[node] = mask_predicate_request(node, static_provenance=static_provenance)
        except (ValueError, KeyError, EDFExportError):
            continue
    while candidates:
        consumed = set().union(*(entry[2] for entry in candidates.values()))
        internal = consumed | candidates.keys()
        accepted = {node: entry for node, entry in candidates.items()
                    if all(set(part.users) <= internal for part in entry[2])}
        if len(accepted) == len(candidates):
            return {node: (operands, attrs) for node, (operands, attrs, _) in candidates.items()}, consumed
        candidates = accepted
    return {}, set()


def build_mask_predicate(specs, attrs):
    """Compile predicate values as internal i32 zero/one, preserving numeric boundaries."""
    steps, final = attrs['steps'], attrs['predicate']
    if (not 1 <= len(steps) <= _MAX_STEPS or type(final) is not int
            or not 0 <= final < len(steps) or not specs):
        raise ValueError('unqualified dynamic predicate region size')
    shapes = [_geometry(spec, DTYPES) for spec in specs]
    dtype = specs[0]['dtype']
    output = shapes[0]
    if 4 * (sum(prod(s) for s in shapes) + sum(prod(step['shape']) for step in steps)
            + prod(output)) > 128 << 20:
        raise ValueError('predicate region working set exceeds 128 MiB')
    axes = {}
    lines = []
    operand_axes = []

    def geometry(names, dtype):
        return '[' + ', '.join(names) + ']/' + dtype

    def new_axes(shape):
        start = len(axes)
        result = [f'A{start+i}' for i in range(len(shape))]
        axes.update(zip(result, shape))
        return result

    def elementwise(name, typed, reads, expression, tactic='Elementwise'):
        lines.append(f'    {name}: {typed} = tk.{tactic}(')
        lines.extend(f'        %{i} = read({value})' for i, value in enumerate(reads))
        lines.extend([f'        %{len(reads)} = ve.exec({expression})', f'        write.to({typed})', '    )'])

    def reshape(name, source, names):
        lines.append(f'    {name}: {geometry(names, "i32")} = reshape({source})')
        return name

    def broadcast_axes(source, target, target_axes):
        offset = len(target) - len(source)
        if offset < 0 or any(n not in (1, target[offset+i]) for i, n in enumerate(source)):
            raise ValueError('predicate cannot broadcast to the destination shape')
        kept = [target_axes[i+offset] for i, n in enumerate(source) if n == target[i+offset]]
        if not kept:
            raise ValueError('scalar mask broadcasting has no qualified ABI')
        return kept

    def broadcast_words(name, source, shape, target, names):
        kept = broadcast_axes(shape, target, names)
        renamed = reshape(name + 'view', source, kept)
        if kept == names:
            return renamed
        typed = geometry(names, 'i32')
        lines.extend([f'    {name}: {typed} = tk.TensorOperation(',
                      f'        %0 = read({renamed}, broadcast_to=[{", ".join(names)}])',
                      f'        write.to({typed})', '    )'])
        return name

    def compare_tensor(name, step, shape):
        lhs, rhs = step['inputs']
        condition = step['condition']
        if (any(type(i) is not int or not 0 <= i < len(specs) for i in (lhs, rhs))
                or specs[lhs]['dtype'] != specs[rhs]['dtype'] or condition not in _COMPARE.values()):
            raise ValueError('tensor predicate needs matching BF16/FP32 input dtypes')
        left_shape, right_shape = shapes[lhs], shapes[rhs]
        rank = max(len(left_shape), len(right_shape))
        padded = [((1,) * (rank - len(s)) + s) for s in (left_shape, right_shape)]
        if tuple(map(max, zip(*padded))) != shape:
            raise ValueError('tensor predicate result differs from broadcast geometry')
        if shape not in (left_shape, right_shape):
            raise ValueError('tensor predicate requires one operand with the full broadcast shape')
        names = new_axes(shape)
        typed = geometry(names, 'i32')
        raw, mask, infinity = (('i32', 2147483647, 2139095040) if specs[lhs]['dtype'] == 'float32'
                               else ('i16', 32767, 32640))
        keys, nan = [], []
        if condition in ('>', '>='):
            lhs, rhs = rhs, lhs
            condition = '<' if condition == '>' else '<='
        for suffix, operand in enumerate((lhs, rhs)):
            prefix = f'{name}p{suffix}'
            source_axes = operand_axes[operand]
            word_type = geometry(source_axes, 'i32')
            bits = prefix + 'bits'
            magnitude = prefix + 'mag'
            lines.append(f'    {bits}: {geometry(source_axes, raw)} = transmute(p{operand})')
            elementwise(magnitude, word_type, [bits], f'%0 &_i i{mask}')
            elementwise(prefix + 'neg', word_type, [magnitude], 'i0 -_fxp %0')
            elementwise(prefix + 'key', word_type, [bits, magnitude, prefix + 'neg'],
                        'if %0 < i0 { %2 } else { %1 }')
            elementwise(prefix + 'nan', word_type, [magnitude],
                        f'if %0 > i{infinity} {{ i1 }} else {{ i0 }}')
            keys.append(broadcast_words(prefix + 'keyfull', prefix + 'key',
                                        shapes[operand], shape, names))
            nan.append(broadcast_words(prefix + 'nanfull', prefix + 'nan',
                                       shapes[operand], shape, names))
        # Saturation preserves both the sign and the zero test for an unbounded difference.
        elementwise(name + 'difference', typed, keys, '%0 -_fxp_sat %1', 'Interleaving')
        elementwise(name + 'unordered', typed, nan, '%0 +_fxp %1')
        test = '<' if condition == '<=' else condition
        threshold = 1 if condition == '<=' else 0
        elementwise(name + 'ordered', typed, [name + 'difference'],
                    f'if %0 {test} i{threshold} {{ i1 }} else {{ i0 }}')
        fallback = 1 if condition == '!=' else 0
        elementwise(name, typed, [name + 'unordered', name + 'ordered'],
                    f'if %0 == i0 {{ %1 }} else {{ i{fallback} }}')
        return names

    params = []
    for i, (spec, shape) in enumerate(zip(specs, shapes)):
        names = new_axes(shape)
        params.append(f'    p{i}: {geometry(names, DTYPES[spec["dtype"]])}')
        operand_axes.append(names)
    output_axes = operand_axes[0]
    step_shapes, step_axes = [], []
    for index, step in enumerate(steps):
        shape = tuple(step['shape'])
        if (not 1 <= len(shape) <= 5 or any(type(n) is not int or n < 1 for n in shape)):
            raise ValueError('mask predicate needs a positive static shape')
        op = step['op']
        name = f'm{index}'
        if op == 'literal':
            if type(step['value']) is not bool:
                raise ValueError('static mask leaf needs a proven bool')
            names = new_axes(shape)
            lines.append(f'    {name}: {geometry(names, "i32")} = full({int(step["value"])})')
        elif op == 'compare':
            operand = step['input']
            condition = step['condition']
            scalar = step['scalar']
            if (type(operand) is not int or not 0 <= operand < len(specs) or shapes[operand] != shape
                    or condition not in _COMPARE.values() or type(scalar) not in (int, float)):
                raise ValueError('predicate comparison requires a literal and exact floating shape')
            literal = _float_literal(scalar, specs[operand]['dtype'])
            # Axis names come from the operand declaration for exact reading.
            names = operand_axes[operand]
            if condition in ('<=', '>='):
                # An unordered float must fail both ordered comparisons.
                expression = (f'if %0 {condition[0]} {literal} {{ i1 }} else '
                              f'{{ if %0 == {literal} {{ i1 }} else {{ i0 }} }}')
            else:
                expression = f'if %0 {condition} {literal} {{ i1 }} else {{ i0 }}'
            elementwise(name, geometry(names, 'i32'), [f'p{operand}'], expression)
        elif op == 'compare_tensor':
            names = compare_tensor(name, step, shape)
        else:
            references = step['args']
            if any(type(i) is not int or not 0 <= i < index for i in references):
                raise ValueError('invalid predicate dependency')
            if len(references) != (2 if op in ('and', 'or') else 1):
                raise ValueError('invalid predicate operation arity')
            left = references[0]
            names = step_axes[left]
            if op == 'all':
                dim, keep = step['dim'], step['keepdim']
                source_shape = step_shapes[left]
                if type(dim) is not int or not -len(names) <= dim < len(names) or type(keep) is not bool:
                    raise ValueError('all needs a static dimension and keepdim')
                dim %= len(names)
                reduced = [axis for i, axis in enumerate(names) if i != dim]
                expected = tuple(1 if keep and i == dim else n for i, n in enumerate(source_shape)
                                 if keep or i != dim)
                if not reduced or shape != expected or source_shape[dim] > 1 << 24:
                    raise ValueError('all output or reduction width differs')
                # Counts of 0/1 up to 2^24 are exact in any FP32 sum order.
                elementwise(f'f{index}', geometry(names, 'f32'), [f'm{left}'], '%0 to_f31')
                sum_type = geometry(reduced, 'f32')
                lines.extend([f'    sum{index}: {sum_type} = tk.ReduceByVe(',
                              f'        %0 = read(f{index})', f'        %1 = ve.exec(+ t[{names[dim]}] %0)',
                              f'        write.to({sum_type})', '    )'])
                comparison = name if not keep else f'all{index}'
                elementwise(comparison, geometry(reduced, 'i32'), [f'sum{index}'],
                            f'if %0 == f{source_shape[dim]}.0 {{ i1 }} else {{ i0 }}')
                if keep:
                    names = reduced[:dim] + new_axes((1,)) + reduced[dim:]
                    reshape(name, comparison, names)
                else:
                    names = reduced
            elif op == 'not' and step_shapes[left] == shape:
                elementwise(name, geometry(names, 'i32'), [f'm{left}'], 'if %0 == i0 { i1 } else { i0 }')
            elif op in ('and', 'or') and any(step_shapes[i] == shape for i in references):
                # Bool and/or commute. Read the operand carrying the full geometry first.
                if step_shapes[left] != shape:
                    references = references[::-1]
                    left = references[0]
                    names = step_axes[left]
                reads = [f'm{left}']
                right = references[1]
                kept = broadcast_axes(step_shapes[right], shape, names)
                reads.append(reshape(f'b{index}', f'm{right}', kept))
                expression = {'and': 'if %0 == i0 { i0 } else { %1 }',
                              'or': 'if %0 == i0 { %1 } else { i1 }'}[op]
                elementwise(name, geometry(names, 'i32'), reads, expression)
            else:
                raise ValueError('predicate logical operation needs a full-shape operand')
        step_axes.append(names)
        step_shapes.append(shape)
    output_type = geometry(output_axes, DTYPES[dtype])
    value = _float_literal(attrs['value'], dtype)
    if steps[final]['op'] == 'literal':
        broadcast_axes(step_shapes[final], output, output_axes)
        # There are no numeric predicate inputs or live i32 operations.
        lines.clear()
        if steps[final]['value']:
            elementwise('y', output_type, ['p0'], value)
        else:
            lines = [f'    y: {output_type} = tk.TensorOperation(',
                     '        %0 = read(p0)', f'        write.to({output_type})', '    )']
        axes = {axis: size for axis, size in axes.items() if axis in output_axes}
    else:
        condition_axes = broadcast_axes(step_shapes[final], output, output_axes)
        condition = reshape('condition', f'm{final}', condition_axes)
        elementwise('y', output_type, ['p0', condition], f'if %1 != i0 {{ {value} }} else {{ %0 }}')
    input_axes = {axis for names in operand_axes for axis in names}
    params.extend(f'    {axis}: Axis' for axis in axes if axis not in input_axes)
    bindings = ', '.join(f'{axis}={size}' for axis, size in axes.items())
    source = f'def mask_predicate<{bindings}>(\n' + ',\n'.join(params) + f'\n) -> {output_type}:\n'
    source += ''.join(f'    assert {axis} == {size}\n' for axis, size in axes.items())
    return StructuredProgram(source + '\n'.join(lines) + '\n    return y\n', output, dtype)


def compile_mask_predicate(specs, attrs, *, artifact_root):
    from .tcl_compiler import compile_source

    program = build_mask_predicate(specs, attrs)
    contract = {
        'inputs': [dict(spec, name=f'p{i}', kind='user_input', user_index=i) for i, spec in enumerate(specs)],
        'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                     'stride': list(_strides(program.shape))}],
        'source_identity': {'kind': 'public-dynamic-mask', 'attributes': attrs},
        'tcl_rule': 'numeric_mask_predicate_v1',
    }
    return compile_source(program.dsl, contract, artifact_root=artifact_root).contract
