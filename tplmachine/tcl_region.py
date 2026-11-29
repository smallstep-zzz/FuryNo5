"""Bounded, functional SSA regions in trusted public TCL syntax.

No archive source is evaluated. Arithmetic boundaries retain the original dtype writes; the
compiler owns scheduling and physical storage. Admission never promises aliasing.
"""
from dataclasses import dataclass
from hashlib import sha256
from math import prod


_REGION_GROUP_KINDS = frozenset({'mm', 'bmm', 'linear', 'batch_linear', 'linear_relu',
                                 'batch_linear_relu', 'add', 'relu'})
_POINTWISE_OPS = frozenset({'add', 'sub', 'mul', 'relu', 'sigmoid'})
# Extended region vocabulary. Binary ops may broadcast a row statistic [...,1] or a
# last-axis vector [W]; add/sub/mul/div may take one static scalar instead of a tensor.
_BINARY = {'add': '%0 + %1', 'sub': '%0 - %1', 'mul': '%0 * %1', 'div': '%0 / %1'}
_UNARY = {'relu': None, 'sigmoid': None, 'neg': 'neg_f %0', 'square': '%0 * %0', 'rsqrt': None}
# Row ops reduce or normalize the last axis inside one tk.ReduceByVe (FP32 arithmetic).
_ROW_OPS = frozenset({'row_sum', 'row_mean', 'softmax', 'layer_norm', 'rms_norm'})
# cast converts BF16 <-> FP32 through the write dtype (mixed-precision norms are cast-wrapped).
_EXTENDED_OPS = frozenset(_BINARY) | frozenset(_UNARY) | _ROW_OPS | {'cast'}


def _finite(value):
    return type(value) in (int, float) and value == value and abs(value) < 3.4e38


def _region_attrs(group):
    """(op, attrs) a plan group becomes inside an extended region, or None."""
    kind = group['kind']
    if kind == 'pointwise':
        op, attrs = group['pointwise']['operation'], dict(group['pointwise']['attributes'] or {})
        if attrs.get('alpha', 1) != 1:
            return None
        attrs.pop('alpha', None)
        if op in _BINARY and set(attrs) <= {'scalar'} and all(_finite(v) for v in attrs.values()):
            return op, attrs
        if op == 'cast' and set(attrs) == {'dtype'} and attrs['dtype'] in ('bfloat16', 'float32'):
            return 'cast', attrs
        return (op, {}) if op in _UNARY and not attrs else None
    if kind == 'softmax':
        attrs, rank = group['softmax'], len(group['specs'][0]['shape'])
        if (attrs.get('dim') in (-1, rank - 1) and not attrs.get('safe') and not attrs.get('half_to_float')
                and attrs.get('dtype') in (None, group['specs'][0]['dtype'])):
            return 'softmax', {}
        return None
    if kind in ('rowwise_sum', 'reduction'):  # the planner calls a last-axis sum 'reduction' off its row geometry
        attrs, rank = group[kind], len(group['specs'][0]['shape'])
        inner = attrs['attributes']
        if (list(inner.get('dims') or []) in ([-1], [rank - 1]) and inner.get('keepdim') is True
                and inner.get('dtype') in (None, group['specs'][0]['dtype'])):
            return {'sum': 'row_sum', 'mean': 'row_mean'}.get(attrs['operation']), {}
    return None


def eligible_group(group, *, extended=True):
    if group['kind'] in _REGION_GROUP_KINDS:
        return True
    if not extended:
        return False
    if group['kind'] == 'pointwise' and group['pointwise']['operation'] in _POINTWISE_OPS \
            and not group['pointwise']['attributes']:
        return True
    found = _region_attrs(group)
    return found is not None and found[0] is not None


@dataclass(frozen=True)
class RegionSource:
    dsl: str
    input_ids: tuple
    output_ids: tuple
    semantic_digest: str
    intermediate_bytes: int
    schedule: str = 'generic'


def _spec(value):
    if not isinstance(value, dict) or set(value) != {'shape', 'dtype', 'stride'}:
        raise ValueError('region tensors require shape, dtype and stride only')
    shape, stride = value['shape'], value['stride']
    if not isinstance(shape, (list, tuple)) or not 1 <= len(shape) <= 4:
        raise ValueError('region tensor rank must be 1..4')
    if any(type(d) is not int or d <= 0 for d in shape):
        raise ValueError('region dimensions must be positive static integers')
    expected = [prod(shape[i+1:]) for i in range(len(shape))]
    if (value['dtype'] not in ('bfloat16', 'float32') or not isinstance(stride, (list, tuple))
            or any(type(s) is not int for s in stride) or list(stride) != expected):
        raise ValueError('region requires dense contiguous BF16/FP32 values without casts')
    return {'shape': list(shape), 'dtype': value['dtype'], 'stride': expected}


def _broadcast(shape, out):
    """'same', 'row' ([...,1] statistic) or 'column' ([W] vector) when shape broadcasts to out."""
    if shape == out:
        return 'same'
    if len(out) >= 2 and len(shape) == len(out) and shape[:-1] == out[:-1] and shape[-1] == 1 < out[-1]:
        return 'row'
    if len(out) >= 2 and shape == [out[-1]]:
        return 'column'
    return None


def _valid_row(op, shapes, shape, attrs):
    if not shapes or len(shapes[0]) < 2 or shapes[0][-1] < 2:
        return False  # the reduced last axis needs a row prefix and two or more elements
    x = shapes[0]
    if op in ('row_sum', 'row_mean'):
        return len(shapes) == 1 and not attrs and shape == x[:-1] + [1]
    if op == 'softmax':
        return len(shapes) == 1 and not attrs and shape == x
    most = 3 if op == 'layer_norm' else 2
    eps = attrs.get('eps')
    return (1 <= len(shapes) <= most and set(attrs) == {'eps'} and _finite(eps) and eps > 0
            and shape == x and all(s == [x[-1]] for s in shapes[1:]))


def _gated_linear_source(specs, inputs, nodes):
    """Keep the same token and feature axes through both BF16 projections."""
    if [node['op'] for node in nodes] != ['linear', 'mul', 'linear']:
        return None
    up, gate, down = nodes
    if len(up['inputs']) != 2 or len(down['inputs']) != 2:
        return None
    x, up_weight = up['inputs']
    if down['inputs'][0] != gate['output'] or gate['inputs'].count(up['output']) != 1:
        return None
    down_weight = down['inputs'][1]
    gate_value = next(i for i in gate['inputs'] if i != up['output'])
    shapes = {x: ['R', 'H'], up_weight: ['I', 'H'], gate_value: ['R', 'I'], down_weight: ['O', 'I']}
    if len(shapes) != 4 or shapes.keys() != set(inputs):
        return None
    x_shape = specs[x]['shape']
    if len(x_shape) == 3:
        shapes[x] = ['B', 'R', 'H']
        shapes[gate_value] = ['B', 'R', 'I']
    rows, hidden = prod(x_shape[:-1]), x_shape[-1]
    intermediate = specs[up_weight]['shape'][0]
    dimensions = {'R': rows, 'H': hidden, 'I': intermediate, 'O': specs[down_weight]['shape'][0]}
    if len(x_shape) == 3:
        dimensions.update(B=x_shape[0], R=x_shape[1])
    values = {name: f'p{i}' for i, name in enumerate(inputs)}
    parameters = ',\n'.join(f'    {values[name]}: [{",".join(shapes[name])}]/bf16' for name in inputs)
    layout = ','.join([*shapes[x][:-1], 'O'])
    features = ','.join(shapes[gate_value])
    values[up['output']] = 'projected'
    left, right = (values[name] for name in gate['inputs'])
    bindings = ', '.join(f'{name}={size}' for name, size in dimensions.items())
    assertions = ''.join(f'    assert {name} == {size}\n' for name, size in dimensions.items())
    # The explicit writes preserve the original BF16 rounding before and after the gate.
    return f'''def region<{bindings}>(
{parameters}
) -> [{layout}]/bf16:
{assertions}    projected: [{features}]/bf16 = tk.EinsumByDpe(
        %0 = read({values[x]})
        %1 = read({values[up_weight]})
        %2 = dpe.exec(%0,%1 -> [{features}])
        write.to([{features}]/bf16)
    )
    gated: [{features}]/bf16 = tk.Interleaving(
        %0 = read({left})
        %1 = read({right})
        %2 = ve.exec(%0 * %1)
        write.to([{features}]/bf16)
    )
    result: [{layout}]/bf16 = tk.EinsumByDpe(
        %0 = read(gated)
        %1 = read({values[down_weight]})
        %2 = dpe.exec(%0,%1 -> [{layout}])
        write.to([{layout}]/bf16)
    )
    return result
'''


def emit_region(region, *, max_ops=8, max_abi=16, max_intermediate_bytes=64 << 20):
    """Build a single root kernel from validated metadata, never model names.

    Input: {tensors:{id:{shape,dtype,stride}}, inputs:[id],
    nodes:[{op,inputs:[id],output:id}], outputs:[id]}. Allowed operations:
    BF16 mm, bmm and linear (optional bias), and same-shape pointwise arithmetic/activation. Shapes are static;
    layouts/mutation/dynamic scalar attributes belong to separate qualified rules.
    intermediate_bytes conservatively sums every produced tensor, including
    live-outs; it is a logical admission bound, not physical HBM measurement.
    """
    for limit in (max_ops, max_abi, max_intermediate_bytes):
        if type(limit) is not int or limit <= 0:
            raise ValueError('region limits must be positive integers')
    if max_ops > 8 or max_abi > 16:
        raise ValueError('initial qualified region scope is at most 8 operations/16 ABI tensors')
    if not isinstance(region, dict) or set(region) != {'tensors', 'inputs', 'nodes', 'outputs'}:
        raise ValueError('region requires tensors, inputs, nodes and outputs')
    tensors, inputs, nodes, outputs = (region[k] for k in ('tensors', 'inputs', 'nodes', 'outputs'))
    if not isinstance(tensors, dict) or any(not isinstance(k, str) or not k for k in tensors):
        raise ValueError('tensor IDs must be nonempty strings')
    specs = {k: _spec(v) for k, v in tensors.items()}
    for ids in (inputs, outputs):
        if (not isinstance(ids, (list, tuple)) or not ids
                or any(not isinstance(k, str) or k not in specs for k in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('region inputs/outputs must be unique known tensor IDs')
    if (not isinstance(nodes, (list, tuple)) or not 1 <= len(nodes) <= max_ops
            or len(inputs) + len(outputs) > max_abi):
        raise ValueError('region operation/ABI limit exceeded')
    known = set(inputs)
    normalized = []
    intermediate_bytes = 0
    for node in nodes:
        if not isinstance(node, dict) or not {'op', 'inputs', 'output'} <= set(node) <= {'op', 'inputs', 'output', 'attrs'}:
            raise ValueError('node requires op, inputs, output and optional attrs only')
        op, args, out = node['op'], node['inputs'], node['output']
        attrs = node.get('attrs') or {}
        if not isinstance(attrs, dict):
            raise ValueError('node attrs must be a dict')
        if op not in ('mm', 'bmm', 'linear', *_POINTWISE_OPS, *_EXTENDED_OPS):
            raise ValueError('unqualified region operation')
        if (not isinstance(args, (list, tuple)) or any(not isinstance(k, str) or k not in known for k in args)
                or not isinstance(out, str) or out not in specs or out in known):
            raise ValueError('unknown/read-before-write tensor or duplicate SSA output')
        shapes = [specs[k]['shape'] for k in args]
        shape = specs[out]['shape']
        valid = False
        dtype = specs[out]['dtype']
        same_dtype = all(specs[k]['dtype'] == dtype for k in args)
        if op == 'cast':
            valid = (len(shapes) == 1 and shapes[0] == shape and set(attrs) == {'dtype'}
                     and attrs['dtype'] == dtype)
            same_dtype = True
        elif op in _UNARY:
            valid = len(shapes) == 1 and shapes[0] == shape and not attrs
        elif op in _BINARY:
            if 'scalar' in attrs:
                valid = (set(attrs) == {'scalar'} and _finite(attrs['scalar'])
                         and len(shapes) == 1 and shapes[0] == shape)
            else:
                valid = (not attrs and len(shapes) == 2 and shape in shapes
                         and all(_broadcast(s, shape) for s in shapes))
        elif op in _ROW_OPS:
            valid = _valid_row(op, shapes, shape, attrs)
        elif attrs:
            raise ValueError('contractions take no attributes')
        elif dtype != 'bfloat16':
            raise ValueError('contraction regions require BF16')
        elif op == 'mm' and len(shapes) == 2 and all(len(s) == 2 for s in shapes):
            a, b = shapes
            valid = a[1] == b[0] and shape == [a[0], b[1]]
        elif op == 'bmm' and len(shapes) == 2 and all(len(s) == 3 for s in shapes):
            a, b = shapes
            valid = a[0] == b[0] and a[2] == b[1] and shape == [a[0], a[1], b[2]]
        elif op == 'linear' and len(shapes) in (2, 3) and len(shapes[0]) in (2, 3) and len(shapes[1]) == 2:
            a, w = shapes[:2]
            valid = (a[-1] == w[1] and shape == a[:-1] + [w[0]]
                     and (len(shapes) == 2 or shapes[2] == [w[0]]))
        if not valid or not same_dtype:
            raise ValueError('operation arity/shape differs from qualified semantics')
        known.add(out)
        normalized.append({'op': op, 'inputs': list(args), 'output': out, 'attrs': dict(attrs)})
        intermediate_bytes += (2 if dtype == 'bfloat16' else 4) * prod(shape)
    if any(k not in known for k in outputs) or known != set(specs):
        raise ValueError('unproduced outputs or unused tensor declarations')
    needed = set(outputs)
    for node in reversed(normalized):
        if node['output'] not in needed:
            raise ValueError('dead region operations are not admitted')
        needed.update(node['inputs'])
    if not set(inputs) <= needed or intermediate_bytes > max_intermediate_bytes:
        raise ValueError('unused external inputs or intermediate memory limit exceeded')

    if list(outputs) == [normalized[-1]['output']]:
        source = _gated_linear_source(specs, inputs, normalized)
        if source is not None:
            digest = sha256(('tcl-region-gated-linear-v1\n' + source).encode()).hexdigest()
            return RegionSource(source, tuple(inputs), tuple(outputs), digest, intermediate_bytes,
                                schedule='gated_linear')

    sizes, axes, variables, lines = {}, {}, {}, []

    def fresh(shape):
        result = []
        for size in shape:
            name = f'A{len(sizes)}'
            sizes[name] = size
            result.append(name)
        return result

    def typed(names, key):
        dtype = 'bf16' if specs[key]['dtype'] == 'bfloat16' else 'f32'
        return '[' + ', '.join(names) + ']/' + dtype

    def rename(key, target):
        if axes[key] == target:
            return variables[key]
        name = f'r{len(lines)}'
        lines.append(f'    {name}: {typed(target, key)} = reshape({variables[key]})')
        return name

    def short(dtype):
        return 'bf16' if dtype == 'bfloat16' else 'f32'

    def ty(names, dtype):
        return '[' + ', '.join(names) + ']/' + dtype

    def materialize(name, body, names, dtype, kind='TensorOperation'):
        lines.append(f'    {name}: {ty(names, dtype)} = tk.{kind}(\n' + '\n'.join(body)
                     + f'\n        write.to({ty(names, dtype)})\n    )')
        return name

    def operand(key, target, shape):
        """The operand on the output axes; a row statistic or [W] vector is broadcast first."""
        how = _broadcast(specs[key]['shape'], shape)
        if how == 'same':
            return rename(key, target)
        source = rename(key, target[:-1] if how == 'row' else [target[-1]])
        return materialize(f'b{len(lines)}', [f'        %0 = read({source}, broadcast_to=[{", ".join(target)}])'],
                           target, short(specs[key]['dtype']))

    def row_op(i, node, target):
        """softmax / layer_norm / rms_norm / row_sum / row_mean over the last axis, FP32 arithmetic."""
        op, args, out = node['op'], node['inputs'], node['output']
        width = specs[args[0]]['shape'][-1]
        reduced = op in ('row_sum', 'row_mean')
        x_axes = target[:-1] + fresh([width]) if reduced else target
        axis, inv = x_axes[-1], 'f' + repr(1.0 / width)
        out_dt = short(specs[out]['dtype'])
        body = [f'        %0 = read({rename(args[0], x_axes)}, typecast_to=f32)']
        if op == 'softmax':
            body += [f'        %1 = ve.exec(max_f t[{axis}] %0)', '        %2 = ve.exec(%0 - %1)',
                     '        %3 = ve.exec(exp %2)', f'        %4 = ve.exec(+ t[{axis}] %3)',
                     '        %5 = ve.exec(%3 / %4)']
        elif reduced:
            body.append(f'        %1 = ve.exec(+ t[{axis}] %0)')
            if op == 'row_mean':
                body.append(f'        %2 = ve.exec(%1 * {inv})')
            total = materialize(f'n{i}', body, target[:-1], out_dt, 'ReduceByVe')
            lines.append(f'    v{i}: {ty(target, out_dt)} = reshape({total})')
            return
        else:
            eps = 'f' + repr(float(node['attrs']['eps']))
            if op == 'layer_norm':
                body += [f'        %1 = ve.exec(+ t[{axis}] %0)', f'        %2 = ve.exec(%1 * {inv})',
                         '        %3 = ve.exec(%0 - %2)', '        %4 = ve.exec(%3 * %3)']
                centered = 3
            else:
                body += ['        %4 = ve.exec(%0 * %0)']
                centered = 0
            body += [f'        %5 = ve.exec(+ t[{axis}] %4)', f'        %6 = ve.exec(%5 * {inv})',
                     f'        %7 = ve.exec(%6 + {eps})', '        %8 = ve.exec(sqrt %7)',
                     '        %9 = ve.exec(f1.0 / %8)', f'        %10 = ve.exec(%{centered} * %9)']
        affine = args[1:]
        if not affine:
            materialize(f'v{i}', body, target, out_dt, 'ReduceByVe')
            return
        normalized = materialize(f'n{i}', body, target, 'f32', 'ReduceByVe')
        reads = [f'        %0 = read({normalized})']
        for j, key in enumerate(affine, 1):
            vector = materialize(f'w{i}_{j}', [f'        %0 = read({rename(key, [target[-1]])}, typecast_to=f32)'],
                                 [target[-1]], 'f32')
            wide = materialize(f'bw{i}_{j}', [f'        %0 = read({vector}, broadcast_to=[{", ".join(target)}])'],
                               target, 'f32')
            reads.append(f'        %{j} = read({wide})')
        n = len(affine) + 1
        reads.append(f'        %{n} = ve.exec(%0 * %1)')
        if len(affine) == 2:
            reads.append(f'        %{n + 1} = ve.exec(%{n} + %2)')
        materialize(f'v{i}', reads, target, out_dt, 'Elementwise')

    for i, key in enumerate(inputs):
        variables[key], axes[key] = f'p{i}', fresh(specs[key]['shape'])
    parameters = [f'    {variables[k]}: {typed(axes[k], k)}' for k in inputs]
    pointwise = (all(node['op'] in _POINTWISE_OPS for node in normalized)
                 and all(spec['shape'] == specs[inputs[0]]['shape'] for spec in specs.values()))
    flat = pointwise and len(specs[inputs[0]]['shape']) == 4
    # The shared-axis schedule helped the three-op chain but regressed the
    # measured two-op gate. Keep that incumbent schedule for two operations.
    share_axes = pointwise and len(normalized) >= 3 and any(n['op'] == 'sigmoid' for n in normalized)
    pointwise_axes = (fresh([prod(specs[inputs[0]]['shape'])]) if flat
                      else axes[inputs[0]]) if share_axes else None
    for i, node in enumerate(normalized):
        op, args, out = node['op'], node['inputs'], node['output']
        shape = specs[out]['shape']
        target = pointwise_axes if pointwise_axes is not None else fresh([prod(shape)] if flat else shape)
        axes[out], variables[out] = target, f'v{i}'
        if op in ('linear', 'mm', 'bmm'):
            reduction = fresh([specs[args[0]]['shape'][-1]])[0]
            lhs_axes = target[:-1] + [reduction]
            rhs_axes = ([target[-1], reduction] if op == 'linear' else
                        ([target[0], reduction, target[-1]] if op == 'bmm' else [reduction, target[-1]]))
            operands = [rename(args[0], lhs_axes), rename(args[1], rhs_axes)]
            if len(args) == 3:
                operands.append(rename(args[2], [target[-1]]))
            body = [f'        %{j} = read({value})' for j, value in enumerate(operands)]
            acc = len(operands)
            body.append(f'        %{acc} = dpe.exec(%0,%1 -> [{", ".join(target)}])')
            if len(args) == 3:
                body.append(f'        %{acc+1} = ve.exec(%{acc} + %2)')
            kind = 'EinsumByDpe'
        elif op in _ROW_OPS:
            row_op(i, node, target)
            continue
        else:
            operands = [operand(k, target, shape) for k in args]
            body = [f'        %{j} = read({value})' for j, value in enumerate(operands)]
            scalar = node['attrs'].get('scalar')
            if scalar is not None:
                body.append(f'        %1 = ve.exec({_BINARY[op].replace("%1", "f" + repr(float(scalar)))})')
            elif op == 'cast':
                pass  # the write dtype converts
            elif op == 'rsqrt':
                body += ['        %1 = ve.exec(sqrt %0)', '        %2 = ve.exec(f1.0 / %1)']
            elif op in ('neg', 'square', 'div'):
                body.append(f'        %{len(args)} = ve.exec({(_UNARY | _BINARY)[op]})')
            elif op == 'sigmoid':
                # Match the standalone sigmoid rule, including its dtype write
                # before a following multiply; x/(1+exp(-x)) is not equivalent.
                body += ['        %1 = ve.exec(neg_f %0)',
                         '        %2 = ve.exec(exp %1)',
                         '        %3 = ve.exec(%2 + f1.0)',
                         '        %4 = ve.exec(f1.0 / %3)']
            else:
                expression = {
                    'add': '%0 + %1', 'sub': '%0 - %1', 'mul': '%0 * %1',
                    'relu': 'if %0 < f0.0 { f0.0 } else { %0 }',
                }[op]
                body.append(f'        %{len(args)} = ve.exec({expression})')
            kind = ('Interleaving' if op == 'add' and scalar is None and specs[out]['dtype'] == 'bfloat16'
                    else 'Elementwise')
        body.append(f'        write.to({typed(target, out)})')
        lines.append(f'    v{i}: {typed(target, out)} = tk.{kind}(\n' + '\n'.join(body) + '\n    )')
    if flat:
        for key in outputs:
            target = fresh(specs[key]['shape'])
            variables[key] = rename(key, target)
            axes[key] = target
    output_types = [typed(axes[k], k) for k in outputs]
    result_type = ', '.join(output_types)
    bindings = ', '.join(f'{a}={size}' for a, size in sizes.items())
    parameters += [f'    {a}: Axis' for a in sizes if not any(a in axes[k] for k in inputs)]
    source = f'def region<{bindings}>(\n' + ',\n'.join(parameters) + f'\n) -> {result_type}:\n'
    source += ''.join(f'    assert {a} == {size}\n' for a, size in sizes.items())
    source += '\n'.join(lines) + '\n    return '
    source += ', '.join(variables[k] for k in outputs)
    # Emitted names are ordinal: repeated layers reuse a digest despite FX IDs.
    digest = sha256(('tcl-region-v2\ndtype_at_each_arithmetic_node\n' + source + '\n').encode()).hexdigest()
    return RegionSource(source + '\n', tuple(inputs), tuple(outputs), digest, intermediate_bytes)
