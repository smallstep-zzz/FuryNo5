"""Bounded predicate regions using numeric operations and boolean boundaries."""
from math import isfinite, prod
import struct

from .edf_export import _tensor
from .structured_matrix import DTYPES, StructuredProgram, _encoded_fill, _float_literal
from .tcl_layout import _strides

_COMPARE = {'aten.gt.Scalar': '>', 'aten.ge.Scalar': '>=',
            'aten.lt.Scalar': '<', 'aten.le.Scalar': '<=',
            'aten.eq.Scalar': '==', 'aten.ne.Scalar': '!='}
_TENSOR_COMPARE = {target.replace('.Scalar', '.Tensor'): op for target, op in _COMPARE.items()}
_BINARY = {'aten.__and__.Tensor': 'and', 'aten.logical_and.default': 'and',
           'aten.__or__.Tensor': 'or', 'aten.logical_or.default': 'or',
           'aten.__xor__.Tensor': 'xor', 'aten.logical_xor.default': 'xor',
           'aten.bitwise_and.Tensor': 'and', 'aten.bitwise_or.Tensor': 'or',
           'aten.bitwise_xor.Tensor': 'xor'}
_NOT = {'aten.bitwise_not.default', 'aten.logical_not.default'}
_BOOL_SCALAR = {'aten.bitwise_and.Scalar': 'and', 'aten.bitwise_or.Scalar': 'or',
                'aten.bitwise_xor.Scalar': 'xor'}
_CLASSIFY = {'aten.isnan.default': 'isnan', 'aten.isinf.default': 'isinf'}
_ANY = {'aten.any.default', 'aten.any.dim', 'aten.any.dims'}
_BOOL_OUTPUTS = set(_TENSOR_COMPARE) | _COMPARE.keys() | _BINARY.keys() | _NOT | _CLASSIFY.keys() | _ANY | _BOOL_SCALAR.keys()
_OPERAND_DTYPES = DTYPES | {'bool': 'bool', 'int32': 'i32'}
_MAX_STEPS = 32
_SINKS = {'aten.masked_fill.Scalar': 1, 'aten.where.self': 0}
_INTEGER_BITWISE = {'and':'&_i','or':'|_i','xor':'^_i'}


def materialize_cross_comparisons(exported):
    """Stage the two broadcast copies outside the ordered comparison kernel."""
    def eligible(node):
        target=str(node.target)
        return target in _TENSOR_COMPARE and node.users and all(
            user.op == 'output' or (user.op == 'call_function' and str(user.target) in _SINKS
               and len(user.args) == 3 and user.args[_SINKS[str(user.target)]] is node)
            for user in node.users)

    return materialize_pair_broadcasts(exported,eligible,cross_only=True)


def materialize_pair_broadcasts(exported,eligible,*,cross_only=False):
    """Put explicit static broadcasts at the boundaries of typed binary kernels."""
    import torch

    graph = exported.graph
    changed = 0
    copies = {}
    for node in tuple(graph.nodes):
        if node.op != 'call_function' or len(node.args)!=2 or node.kwargs or not eligible(node):
            continue
        meta = node.meta.get('val')
        args = [arg.meta.get('val') if isinstance(arg, torch.fx.Node) else None for arg in node.args]
        if (not isinstance(meta, torch.Tensor) or not 1 <= meta.ndim <= 5
                or any(type(n) is not int or n <= 0 for n in meta.shape)
                or any(not isinstance(value, torch.Tensor) or not value.is_contiguous() for value in args)
                or all(value.shape==meta.shape for value in args)
                or cross_only and any(value.shape==meta.shape for value in args)
                or args[0].dtype != args[1].dtype or args[0].dtype not in (torch.float32, torch.bfloat16)
                or meta.numel() * args[0].element_size() > 32 << 20):
            continue
        shape = tuple(meta.shape)
        marked = []
        for operand, value in zip(node.args, args):
            if value.shape==meta.shape:
                marked.append(operand)
                continue
            key = operand, shape
            if key not in copies:
                with graph.inserting_before(node):
                    copied = graph.call_function(torch.ops.aten.expand_copy.default, (operand, list(shape)))
                copied.meta['val'] = torch.ops.aten.expand_copy.default(value, list(shape))
                copies[key] = copied
            marked.append(copies[key])
        node.args = tuple(marked)
        changed += 1
    if changed:
        graph.lint()
        exported.graph_module.recompile()
    return changed


def _geometry(spec, dtype):
    shape = tuple(spec['shape'])
    if (spec['dtype'] not in dtype or len(shape) > 5
            or any(type(n) is not int or n < 1 for n in shape)
            or len(spec['stride']) != len(shape)
            or any(type(s) is not int or (n != 1 and s != d)
                   for n, s, d in zip(shape, spec['stride'], _strides(shape)))):
        raise ValueError('mask region needs dense positive static tensor boundaries')
    return shape


def mask_predicate_request(node, *, static_provenance=None, bool_output=False):
    """Convert the proven bool subtree to bounded, serializable numeric steps."""
    import torch
    from torch.fx import Node

    target = str(node.target)
    is_where = target == 'aten.where.self'
    if bool_output:
        mask, operands = node, []
    else:
        if target not in _SINKS or len(node.args) != 3 or node.kwargs:
            raise ValueError('mask region needs a positional numeric sink')
        if is_where:
            mask, fill, values = node.args
        else:
            values, mask, fill = node.args
        operands = [values, fill] if is_where else [values]
        if any(not isinstance(arg, Node) for arg in operands):
            raise ValueError('mask region needs tensor value inputs')
    predicates = {}
    steps = []
    static_provenance = static_provenance or {}

    def input_index(value):
        if value not in operands:
            operands.append(value)
        return operands.index(value)

    def truth(value, depth):
        if not isinstance(value, Node):
            raise ValueError('logical operations need tensor operands')
        spec = _tensor(value.meta.get('val'), value.name)
        if spec['dtype'] == 'bool':
            return predicate(value, depth)
        if spec['dtype'] not in ('int32', *DTYPES) or len(steps) >= _MAX_STEPS:
            raise ValueError('logical truth needs bool, int32, BF16 or FP32')
        steps.append({'op': 'truth', 'shape': spec['shape'], 'input': input_index(value)})
        return len(steps)-1

    def predicate(value, depth=0):
        if not isinstance(value, Node):
            raise ValueError('mask region needs a tensor predicate')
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
        if (value.op == 'placeholder' or value is not node and target in _BOOL_OUTPUTS
                and any(user.op == 'output' for user in value.users)):
            if value not in operands:
                operands.append(value)
            step = {'op': 'bool_input', 'input': operands.index(value)}
        elif target in _CLASSIFY and len(args) == 1 and not value.kwargs and isinstance(args[0], Node):
            operand = args[0]
            if operand not in operands:
                operands.append(operand)
            step = {'op': _CLASSIFY[target], 'input': operands.index(operand)}
        elif target in _COMPARE and len(args) == 2 and not value.kwargs and isinstance(args[0], Node):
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
            convert = truth if target.startswith('aten.logical_') else predicate
            step = {'op': _BINARY[target], 'args': [convert(x, depth+1) for x in args]}
        elif target in _BOOL_SCALAR and len(args) == 2 and type(args[1]) is bool and not value.kwargs:
            left = predicate(args[0], depth+1)
            if len(steps)+1 >= _MAX_STEPS:
                raise ValueError('mask graph exceeds its bounded region size')
            right = len(steps)
            steps.append({'op': 'literal', 'value': args[1], 'shape': list(shape)})
            step = {'op': _BOOL_SCALAR[target], 'args': [left, right]}
        elif target in _NOT and len(args) == 1 and not value.kwargs:
            convert = truth if target == 'aten.logical_not.default' else predicate
            step = {'op': 'not', 'args': [convert(args[0], depth+1)]}
        elif target in _ANY:
            if target == 'aten.any.default':
                if len(args) != 1 or value.kwargs:
                    raise ValueError('unexpected any.default arguments')
                dims, keep = None, False
            else:
                attrs = dict(zip(('dim', 'keepdim'), args[1:]))
                if (not 1 <= len(args) <= 3 or set(value.kwargs) - {'dim', 'keepdim'}
                        or attrs.keys() & value.kwargs.keys()):
                    raise ValueError('any needs static axes and keepdim')
                attrs.update(value.kwargs)
                if target == 'aten.any.dim' and 'dim' not in attrs:
                    raise ValueError('any.dim needs an explicit axis')
                dims = [attrs['dim']] if target == 'aten.any.dim' else attrs.get('dim')
                keep = attrs.get('keepdim', False)
            if dims is not None and not isinstance(dims, (tuple, list)):
                raise ValueError('any needs static axes')
            step = {'op': 'any', 'args': [truth(args[0], depth+1)], 'dims': dims, 'keepdim': keep}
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
    attrs = {'steps': steps, 'predicate': index}
    attrs.update({'bool_output': True} if bool_output else {'true_input': 1} if is_where else {'value': _encoded_fill(fill)})
    program = build_mask_predicate([_tensor(v.meta.get('val'), v.name) for v in operands], attrs)
    result = _tensor(node.meta.get('val'), node.name)
    if tuple(result['shape']) != program.shape or result['dtype'] != program.dtype:
        raise ValueError('dynamic masked fill differs from the captured output')
    return operands, attrs, set(predicates) - set(operands) - {node}


def collect_mask_predicates(graph, claimed=(), *, static_provenance=None):
    """Claim only bool DAGs consumed entirely by accepted numeric regions."""
    from .edf_export import EDFExportError

    candidates = {}
    for node in graph.nodes:
        if node in claimed or node.op != 'call_function':
            continue
        target = str(node.target)
        bool_output = target in _BOOL_OUTPUTS and any(user.op == 'output' for user in node.users)
        if not bool_output and target not in _SINKS:
            continue
        try:
            candidates[node] = mask_predicate_request(node, static_provenance=static_provenance, bool_output=bool_output)
        except (ValueError, KeyError, EDFExportError):
            continue
    while candidates:
        consumed = set().union(*(entry[2] for entry in candidates.values())) - candidates.keys()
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
    shapes = [_geometry(spec, _OPERAND_DTYPES) for spec in specs]
    if any(not shape for shape in shapes):
        raise ValueError('predicate scalar inputs need a separately qualified ABI')
    bool_output = attrs.get('bool_output') is True
    dtype = 'bool' if bool_output else specs[0]['dtype']
    output = tuple(steps[final]['shape']) if bool_output else shapes[0]
    if not bool_output and 'true_input' not in attrs and dtype not in DTYPES:
        raise ValueError('numeric mask needs a floating payload')
    true_input = attrs.get('true_input')
    if true_input is not None and (type(true_input) is not int or not 0 < true_input < len(specs)
                                  or specs[true_input]['dtype'] != dtype or shapes[true_input] != output):
        raise ValueError('where requires equal dense numeric payloads')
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

    def ordered_key(prefix, operand):
        names = operand_axes[operand]
        word_type = geometry(names, 'i32')
        raw, mask, infinity = (('i32', 2147483647, 2139095040) if specs[operand]['dtype'] == 'float32'
                               else ('i16', 32767, 32640))
        bits, mag, neg = (prefix + part for part in ('bits', 'mag', 'neg'))
        key, nan = prefix + 'key', prefix + 'nan'
        lines.append(f'    {bits}: {geometry(names, raw)} = transmute(p{operand})')
        elementwise(mag, word_type, [bits], f'%0 &_i i{mask}')
        elementwise(neg, word_type, [mag], 'i0 -_fxp %0')
        elementwise(key, word_type, [bits, mag, neg], 'if %0 < i0 { %2 } else { %1 }')
        elementwise(nan, word_type, [mag], f'if %0 > i{infinity} {{ i1 }} else {{ i0 }}')
        return key, nan

    def ordered_scalar(name, typed, operand, scalar, condition):
        key, nan = ordered_key(name, operand)
        bits, = struct.unpack('<I', struct.pack('<f', scalar))
        width = 32 if specs[operand]['dtype'] == 'float32' else 16
        bits >>= 32 - width
        mask = (1 << (width - 1)) - 1
        limit = bits & mask
        if bits > mask:
            limit = -limit
        if condition == '<=':
            condition, limit = '<', limit + 1
        elif condition == '>=':
            condition, limit = '>', limit - 1
        elementwise(name + 'ordered', typed, [key], f'if %0 {condition} i{limit} {{ i1 }} else {{ i0 }}')
        unmatched = 1 if condition == '!=' else 0
        elementwise(name, typed, [nan, name + 'ordered'],
                    f'if %0 == i0 {{ %1 }} else {{ i{unmatched} }}')

    def compare_tensor(name, step, shape):
        lhs, rhs = step['inputs']
        condition = step['condition']
        if (any(type(i) is not int or not 0 <= i < len(specs) for i in (lhs, rhs))
                or specs[lhs]['dtype'] not in DTYPES or specs[lhs]['dtype'] != specs[rhs]['dtype']
                or condition not in _COMPARE.values()):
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
        keys, nan = [], []
        if condition in ('>', '>='):
            lhs, rhs = rhs, lhs
            condition = '<' if condition == '>' else '<='
        for suffix, operand in enumerate((lhs, rhs)):
            prefix = f'{name}p{suffix}'
            key, unordered = ordered_key(prefix, operand)
            keys.append(broadcast_words(prefix + 'keyfull', key,
                                        shapes[operand], shape, names))
            nan.append(broadcast_words(prefix + 'nanfull', unordered,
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
        params.append(f'    p{i}: {geometry(names, _OPERAND_DTYPES[spec["dtype"]])}')
        operand_axes.append(names)
    step_shapes, step_axes = [], []
    for index, step in enumerate(steps):
        shape = tuple(step['shape'])
        if (len(shape) > 5 or any(type(n) is not int or n < 1 for n in shape)):
            raise ValueError('mask predicate needs a positive static shape')
        op = step['op']
        name = f'm{index}'
        if op == 'literal':
            if type(step['value']) is not bool:
                raise ValueError('static mask leaf needs a proven bool')
            names = new_axes(shape)
            lines.append(f'    {name}: {geometry(names, "i32")} = full({int(step["value"])})')
        elif op in ('bool_input', 'isnan', 'isinf', 'truth'):
            operand = step['input']
            if type(operand) is not int or not 0 <= operand < len(specs) or shapes[operand] != shape:
                raise ValueError('unqualified predicate input geometry')
            names = operand_axes[operand]
            if op == 'bool_input':
                if specs[operand]['dtype'] != 'bool':
                    raise ValueError('expected a boolean input')
                lines.append(f'    {name}byte: {geometry(names, "i8")} = transmute(p{operand})')
                elementwise(name, geometry(names, 'i32'), [name + 'byte'],
                            'if %0 != i0 { i1 } else { i0 }')
            elif op == 'truth' and specs[operand]['dtype'] == 'int32':
                elementwise(name, geometry(names, 'i32'), [f'p{operand}'],
                            'if %0 != i0 { i1 } else { i0 }')
            else:
                operand_dtype = specs[operand]['dtype']
                if operand_dtype not in DTYPES:
                    raise ValueError('floating classification needs FP32/BF16')
                raw, mask, infinity = (('i32', 2147483647, 2139095040) if operand_dtype == 'float32'
                                       else ('i16', 32767, 32640))
                lines.append(f'    {name}bits: {geometry(names, raw)} = transmute(p{operand})')
                elementwise(name + 'mag', geometry(names, 'i32'), [name + 'bits'], f'%0 &_i i{mask}')
                compare, threshold = {'isnan': ('>', infinity), 'isinf': ('==', infinity),
                                      'truth': ('!=', 0)}[op]
                elementwise(name, geometry(names, 'i32'), [name + 'mag'],
                            f'if %0 {compare} i{threshold} {{ i1 }} else {{ i0 }}')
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
            if bool_output:
                ordered_scalar(name, geometry(names, 'i32'), operand, scalar, condition)
            elif condition in ('<=', '>='):
                # An unordered float must fail both ordered comparisons.
                expression = (f'if %0 {condition[0]} {literal} {{ i1 }} else '
                              f'{{ if %0 == {literal} {{ i1 }} else {{ i0 }} }}')
            else:
                expression = f'if %0 {condition} {literal} {{ i1 }} else {{ i0 }}'
            if not bool_output:
                elementwise(name, geometry(names, 'i32'), [f'p{operand}'], expression)
        elif op == 'compare_tensor':
            names = compare_tensor(name, step, shape)
        else:
            references = step['args']
            if any(type(i) is not int or not 0 <= i < index for i in references):
                raise ValueError('invalid predicate dependency')
            if len(references) != (2 if op in ('and', 'or', 'xor') else 1):
                raise ValueError('invalid predicate operation arity')
            left = references[0]
            names = step_axes[left]
            if op == 'any':
                dims, keep = step['dims'], step['keepdim']
                rank = len(names)
                source_shape = step_shapes[left]
                if (not rank or type(keep) is not bool or dims is not None
                        and any(type(d) is not int or not -rank <= d < rank for d in dims)):
                    raise ValueError('any needs static dimensions and keepdim')
                reduced_dims = tuple(range(rank)) if dims is None else tuple(d % rank for d in dims)
                if len(set(reduced_dims)) != len(reduced_dims):
                    raise ValueError('any dimensions must be distinct')
                expected = tuple(1 if i in reduced_dims else n for i, n in enumerate(source_shape)
                                 if keep or i not in reduced_dims)
                width = prod(source_shape[i] for i in reduced_dims)
                if shape != expected or width > 1 << 24:
                    raise ValueError('any output or reduction width differs')
                if not reduced_dims:
                    reshape(name, f'm{left}', names)
                else:
                    kept = [a for i, a in enumerate(names) if i not in reduced_dims]
                    reduced = [names[i] for i in reduced_dims]
                    carried = kept or new_axes((1,))
                    vector = [*carried, *new_axes((width,))]
                    ordered = geometry([*kept, *reduced], 'i32')
                    lines.extend([f'    ordered{index}: {ordered} = tk.TensorOperation(',
                                  f'        %0 = read(m{left})', f'        write.to({ordered})', '    )'])
                    packed = reshape(f'packed{index}', f'ordered{index}', vector)
                    elementwise(f'f{index}', geometry(vector, 'f32'), [packed], '%0 to_f31')
                    sum_type = geometry(carried, 'f32')
                    lines.extend([f'    sum{index}: {sum_type} = tk.ReduceByVe(',
                                  f'        %0 = read(f{index})',
                                  f'        %1 = ve.exec(+ t[{vector[-1]}] %0)',
                                  f'        write.to({sum_type})', '    )'])
                    elementwise(f'flag{index}', geometry(carried, 'i32'), [f'sum{index}'],
                                'if %0 > f0.0 { i1 } else { i0 }')
                    names = ([new_axes((1,))[0] if i in reduced_dims else a for i, a in enumerate(names)]
                             if keep else kept)
                    reshape(name, f'flag{index}', names)
            elif op == 'all':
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
            elif op in ('and', 'or', 'xor'):
                # Bool and/or commute. Read the operand carrying the full geometry first.
                if step_shapes[left] != shape:
                    references = references[::-1]
                    left = references[0]
                    names = step_axes[left]
                right = references[1]
                if step_shapes[left] == shape:
                    reads = [f'm{left}', reshape(f'b{index}', f'm{right}',
                                                broadcast_axes(step_shapes[right], shape, names))]
                else:
                    names = new_axes(shape)
                    reads = [broadcast_words(f'b{index}p{i}', f'm{ref}', step_shapes[ref], shape, names)
                             for i, ref in enumerate((left, right))]
                expression = {'and': 'if %0 == i0 { i0 } else { %1 }',
                              'or': 'if %0 == i0 { %1 } else { i1 }', 'xor': '%0 ^_i %1'}[op]
                elementwise(name, geometry(names, 'i32'), reads, expression)
            else:
                raise ValueError('predicate logical operation needs a full-shape operand')
        step_axes.append(names)
        step_shapes.append(shape)
    output_axes = step_axes[final] if bool_output else operand_axes[0]
    output_type = geometry(output_axes, _OPERAND_DTYPES[dtype])
    value = _float_literal(attrs['value'], dtype) if not bool_output and true_input is None else None
    if bool_output:
        encode_axes = output_axes or new_axes((1,))
        source = f'm{final}' if output_axes else reshape('scalar_value', f'm{final}', encode_axes)
        elementwise('result_byte', geometry(encode_axes, 'i8'), [source],
                    'if %0 != i0 { i1 } else { i0 }')
        if output_axes:
            lines.append(f'    y: {output_type} = transmute(result_byte)')
        else:
            lines.append(f'    singleton: {geometry(encode_axes, "bool")} = transmute(result_byte)')
            lines.append(f'    y: {output_type} = reshape(singleton)')
    elif steps[final]['op'] == 'literal':
        broadcast_axes(step_shapes[final], output, output_axes)
        # There are no numeric predicate inputs or live i32 operations.
        lines.clear()
        if true_input is None and steps[final]['value']:
            elementwise('y', output_type, ['p0'], value)
        else:
            selected = f'p{true_input}' if steps[final]['value'] else 'p0'
            if selected != 'p0':
                lines.append(f'    aligned: {output_type} = reshape({selected})')
                selected = 'aligned'
            lines.extend([f'    y: {output_type} = tk.TensorOperation(',
                          f'        %0 = read({selected})', f'        write.to({output_type})', '    )'])
        axes = {axis: size for axis, size in axes.items() if any(axis in names for names in operand_axes)}
    else:
        condition_axes = broadcast_axes(step_shapes[final], output, output_axes)
        condition = reshape('condition', f'm{final}', condition_axes)
        if true_input is None:
            elementwise('y', output_type, ['p0', condition], f'if %1 != i0 {{ {value} }} else {{ %0 }}')
        else:
            raw = {'float32': 'i32', 'bfloat16': 'i16', 'bool': 'i8', 'int32': 'i32'}[dtype]
            word_type = geometry(output_axes, raw)
            lines.append(f'    false_words: {word_type} = transmute(p0)')
            lines.append(f'    true_aligned: {output_type} = reshape(p{true_input})')
            lines.append(f'    true_words: {word_type} = transmute(true_aligned)')
            elementwise('selected_words', word_type, ['false_words', condition, 'true_words'],
                        'if %1 != i0 { %2 } else { %0 }')
            lines.append(f'    y: {output_type} = transmute(selected_words)')
    input_axes = {axis for names in operand_axes for axis in names}
    params.extend(f'    {axis}: Axis' for axis in axes if axis not in input_axes)
    bindings = ', '.join(f'{axis}={size}' for axis, size in axes.items())
    source = f'def mask_predicate<{bindings}>(\n' + ',\n'.join(params) + f'\n) -> {output_type}:\n'
    source += ''.join(f'    assert {axis} == {size}\n' for axis, size in axes.items())
    return StructuredProgram(source + '\n'.join(lines) + '\n    return y\n', output, dtype)


def compile_mask_predicate(specs, attrs, *, artifact_root):
    from .tcl_compiler import compile_source

    program = build_integer_scalar_bitwise(specs,attrs) if 'scalar_bits' in attrs else build_mask_predicate(specs, attrs)
    contract = {
        'inputs': [dict(spec, name=f'p{i}', kind='user_input', user_index=i) for i, spec in enumerate(specs)],
        'outputs': [{'name': 'y', 'shape': list(program.shape), 'dtype': program.dtype,
                     'stride': list(_strides(program.shape))}],
        'source_identity': {'kind': 'public-dynamic-mask', 'attributes': attrs},
        'tcl_rule': 'numeric_mask_predicate_v1',
    }
    return compile_source(program.dsl, contract, artifact_root=artifact_root).contract


def integer_scalar_request(node):
    if str(node.target) not in _BOOL_SCALAR or len(node.args)!=2 or node.kwargs or type(node.args[1]) is not int:
        return None
    return {'operator':_BOOL_SCALAR[str(node.target)],'scalar_bits':node.args[1]}


def build_integer_scalar_bitwise(specs,attrs):
    operation=attrs.get('operator');scalar=attrs.get('scalar_bits')
    if (len(specs)!=1 or set(attrs)!={'operator','scalar_bits'} or operation not in _INTEGER_BITWISE
            or type(scalar) is not int or not -(1<<31)<=scalar<1<<31):
        raise ValueError('scalar bitwise operands need signed 32-bit representation')
    spec=specs[0];shape=_geometry(spec,('bool','int32'))
    if not shape:raise ValueError('scalar bitwise needs a non-scalar tensor')
    axes=[f'A{i}' for i in range(len(shape))]
    typed='['+', '.join(axes)+']'
    input_type='bool' if spec['dtype']=='bool' else 'i32'
    bindings=', '.join(f'{a}={n}' for a,n in zip(axes,shape))
    lines=[f'def scalar_bitwise<{bindings}>(p0: {typed}/{input_type}) -> {typed}/i32:']
    lines.extend(f'    assert {a} == {n}' for a,n in zip(axes,shape))
    value='p0'
    if input_type=='bool':
        lines.extend((f'    bytes: {typed}/i8 = transmute(p0)',
                      f'    decoded: {typed}/i32 = tk.Elementwise(',
                      '        %0 = read(bytes)','        %1 = ve.exec(if %0 != i0 { i1 } else { i0 })',
                      f'        write.to({typed}/i32)','    )'))
        value='decoded'
    lines.extend((f'    y: {typed}/i32 = tk.Elementwise(', f'        %0 = read({value})',
                  f'        %1 = ve.exec(%0 {_INTEGER_BITWISE[operation]} i{scalar})',
                  f'        write.to({typed}/i32)','    )','    return y'))
    return StructuredProgram('\n'.join(lines)+'\n',shape,'int32')
