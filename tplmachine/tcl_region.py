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


def eligible_group(group, *, extended=True):
    if group['kind'] in _REGION_GROUP_KINDS:
        return True
    if not extended or group['kind'] != 'pointwise':
        return False
    pointwise = group['pointwise']
    return pointwise['operation'] in _POINTWISE_OPS and not pointwise['attributes']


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
        if not isinstance(node, dict) or set(node) != {'op', 'inputs', 'output'}:
            raise ValueError('node requires op, inputs and output only')
        op, args, out = node['op'], node['inputs'], node['output']
        if op not in ('mm', 'bmm', 'linear', *_POINTWISE_OPS):
            raise ValueError('unqualified region operation')
        if (not isinstance(args, (list, tuple)) or any(not isinstance(k, str) or k not in known for k in args)
                or not isinstance(out, str) or out not in specs or out in known):
            raise ValueError('unknown/read-before-write tensor or duplicate SSA output')
        shapes = [specs[k]['shape'] for k in args]
        shape = specs[out]['shape']
        valid = False
        dtype = specs[out]['dtype']
        same_dtype = all(specs[k]['dtype'] == dtype for k in args)
        if op in ('relu', 'sigmoid'):
            valid = len(shapes) == 1 and shapes[0] == shape
        elif op in ('add', 'sub', 'mul'):
            valid = len(shapes) == 2 and shapes[0] == shapes[1] == shape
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
        normalized.append({'op': op, 'inputs': list(args), 'output': out})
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
        else:
            operands = [rename(k, target) for k in args]
            body = [f'        %{j} = read({value})' for j, value in enumerate(operands)]
            if op == 'sigmoid':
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
            kind = 'Interleaving' if op == 'add' and specs[out]['dtype'] == 'bfloat16' else 'Elementwise'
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
