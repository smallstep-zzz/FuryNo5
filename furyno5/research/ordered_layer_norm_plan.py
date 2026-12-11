"""Declarative replay of the fixture-qualified FP32 ordered LayerNorm stages."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import prod
from operator import getitem
import struct

from ..tcl_layout import _shape, _strides, build_layout


@dataclass(frozen=True)
class OrderedLayerNormPlan:
    tensors: dict
    kernels: dict
    steps: tuple
    inputs: tuple
    outputs: tuple
    epsilon: float = 1e-5


def _fp32(number):
    return struct.unpack('!f', struct.pack('!f', float(number)))[0]


def ordered_layer_norm_request(node):
    """Extract one frozen ATen LayerNorm signature and its live result bindings."""
    import torch
    from torch.fx import Node

    def tensor(value):
        if isinstance(value, Node):
            value = value.meta.get('val')
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                or value.layout != torch.strided or value.requires_grad or not value.is_contiguous()):
            raise ValueError('ordered LayerNorm requires contiguous frozen FP32 metadata')
        return _shape(value.shape)

    native = node.target == torch.ops.aten.native_layer_norm.default
    if not native and node.target != torch.ops.aten.layer_norm.default:
        raise ValueError('expected the public LayerNorm overload')
    keys = ('input', 'normalized_shape', 'weight', 'bias', 'eps') + (() if native else ('cudnn_enable',))
    if len(node.args) > len(keys) or set(node.kwargs) - set(keys):
        raise ValueError('unqualified LayerNorm arguments')
    options = dict(zip(keys, node.args))
    if options.keys() & node.kwargs.keys():
        raise ValueError('duplicate LayerNorm arguments')
    options.update(node.kwargs)
    if any(key not in options for key in keys[:4]) or type(options.get('cudnn_enable', True)) is not bool:
        raise ValueError('ordered LayerNorm requires explicit affine operands')
    x, weight, bias = (options[key] for key in ('input', 'weight', 'bias'))
    if any(not isinstance(value, Node) for value in (x, weight, bias)):
        raise ValueError('ordered LayerNorm requires graph-bound inputs')
    shape = tensor(x)
    normalized = options['normalized_shape']
    if (not isinstance(normalized, (tuple, list)) or tuple(normalized) != shape[-1:]
            or any(tensor(value) != shape[-1:] for value in (weight, bias))):
        raise ValueError('ordered LayerNorm requires a single affine normalization axis')
    eps = options.get('eps', 1e-5)
    program = build_ordered_layer_norm_plan(shape, eps)
    if not native:
        if tensor(node) != shape:
            raise ValueError('LayerNorm output differs from its input geometry')
        return (x, weight, bias), program, {node: 0}

    outputs = node.meta.get('val')
    stats = (*shape[:-1], 1)
    if not isinstance(outputs, (list, tuple)) or tuple(map(tensor, outputs)) != (shape, stats, stats):
        raise ValueError('native LayerNorm requires y, mean, and reciprocal standard deviation')
    live = {}
    for user in node.users:
        if (user.target != getitem or len(user.args) != 2 or user.args[0] is not node or user.kwargs
                or type(user.args[1]) is not int or not -3 <= user.args[1] < 3):
            raise ValueError('native LayerNorm tuple requires explicit static result indices')
        live[user] = user.args[1] % 3
    if not live:
        raise ValueError('native LayerNorm has no live result')
    return (x, weight, bias), program, live


def build_ordered_layer_norm_plan(shape, eps=1e-5, *, surrounding=False):
    """Emit FP32 arithmetic boundaries for aligned inference, with three live outputs.

    The approximation contract is the tested finite-normal domain of the
    compensated FMA and corrected sqrt. Shape matching alone cannot qualify it.
    """
    shape = _shape(shape)
    if not 2 <= len(shape) <= 5 or type(eps) not in (int, float) or eps not in (1e-5, 1e-6):
        raise ValueError('ordered plan requires rank 2..5 and epsilon 1e-5 or 1e-6')
    rows, width = prod(shape[:-1]), shape[-1]
    if rows < 32 or not 128 <= width <= 1024 or width % 128 or rows * width * 4 > 64 << 20:
        raise ValueError('ordered plan requires >=32 rows, width128..1024 aligned to128 and <=64 MiB')
    tensors, kernels, steps, constants = {}, {}, [], {}

    def binding(name, dims, kind='intermediate', dtype='float32'):
        tensors[name] = {'shape': list(dims), 'stride': list(_strides(dims)), 'dtype': dtype, 'kind': kind}
        return name

    def stage(kind, args, dims, attributes, *, dtype='float32'):
        signature = dict(kind=kind, inputs=[tensors[n]['shape'] for n in args],
                         output=list(dims), dtype=dtype, attributes=attributes)
        key = sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
        kernels.setdefault(key, signature)
        output = binding(f'v{len(steps)}', dims, dtype=dtype)
        steps.append({'kernel': key, 'inputs': list(args), 'outputs': [output]})
        return output

    def dims(name):
        return tuple(tensors[name]['shape'])

    def layout(name, *ops):
        ops = (*ops, {'op': 'clone'})
        program = build_layout(dims(name), 'float32', ops)
        return stage('layout', [name], program.output_shape, list(ops))

    def reshape(name, target):
        if dims(name) == target:
            return name
        return layout(name, {'op': 'reshape', 'shape': target})

    def select_flat(name, axis, index):
        out = dims(name)[:axis] + dims(name)[axis + 1:]
        return layout(name, {'op': 'select', 'dim': axis, 'index': index},
                      {'op': 'reshape', 'shape': (prod(out),)})

    def constant(length, value):
        value = _fp32(value)
        key = length, value
        if key not in constants:
            constants[key] = stage('constant', [], (length,), {'value': value})
        return constants[key]

    def unary(name, expression, *, dtype='float32'):
        return stage('arithmetic', [name], dims(name), {'expression': expression}, dtype=dtype)

    def binary(left, operator, right):
        if isinstance(right, str):
            if dims(left) != dims(right):
                raise ValueError('ordered arithmetic requires prepacked same-shape operands')
            return stage('arithmetic', [left, right], dims(left), {'expression': f'%0 {operator} %1'})
        return unary(left, f'%0 {operator} f{_fp32(right)!r}')

    def fma(site, addend, left, right):
        length, = dims(addend)
        if any(dims(n) != (length,) for n in (left, right)):
            raise ValueError('FMA requires packed operands of one length')
        # Lane-mean cancellation can hit the same double-rounding boundary as chunk means.
        kind = 'compensated_odd' if site in ('chunk_mean', 'lane_mean') else 'compensated'
        return stage('fma', [left, right, addend], (length,), {'candidate': kind})

    x = binding('x', shape, 'user_input')
    weight = binding('weight', (width,), 'user_input')
    bias = binding('bias', (width,), 'user_input')
    if surrounding:
        residual = binding('residual', shape, 'user_input')
        x = binary(x, '+', residual)
    inputs = tuple(name for name, spec in tensors.items() if spec['kind'] == 'user_input')
    chunks, lanes = width // 128, 8
    grouped = reshape(x, (rows, chunks, 16, lanes))
    length = rows * chunks * lanes
    mean = m2 = constant(length, 0.)
    for step in range(16):
        value = select_flat(grouped, 2, step)
        delta = binary(value, '-', mean)
        mean = fma('chunk_mean', mean, constant(length, 1 / (step + 1)), delta)
        m2 = fma('chunk_m2', m2, delta, binary(value, '-', mean))
    means = reshape(mean, (rows, chunks, lanes))
    m2s = reshape(m2, (rows, chunks, lanes))

    def merge(a, b):
        count, mean, m2 = a
        extra, other_mean, other_m2 = b
        total = count + extra
        delta = binary(other_mean, '-', mean)
        scaled = binary(delta, '*', extra / total if total else 0.)
        new_mean = binary(mean, '+', scaled)
        new_m2 = fma('stack_m2', binary(m2, '+', other_m2), binary(delta, '*', count), scaled)
        return total, new_mean, new_m2

    depth = (chunks - 1).bit_length()
    zero = constant(rows * lanes, 0.)
    empty = (0, zero, zero)
    stack = [empty] * max(depth, 1)
    for index in range(chunks):
        stack[0] = merge(stack[0], (16, select_flat(means, 1, index), select_flat(m2s, 1, index)))
        mask = index + 1
        for level in range(1, depth):
            if mask & 1:
                break
            stack[level] = merge(stack[level], stack[level - 1])
            stack[level - 1] = empty
            mask >>= 1
    for value in stack[1:]:
        stack[0] = merge(stack[0], value)

    count = 0
    mean = m2 = constant(rows, 0.)
    per_lane, lane_means, lane_m2s = stack[0]
    lane_means = reshape(lane_means, (rows, lanes))
    lane_m2s = reshape(lane_m2s, (rows, lanes))
    for lane in range(lanes):
        delta = binary(select_flat(lane_means, 1, lane), '-', mean)
        fraction = per_lane / (count + per_lane)
        mean = fma('lane_mean', mean, constant(rows, fraction), delta)
        scaled = binary(binary(delta, '*', delta), '*', fraction)
        correction = fma('lane_m2', select_flat(lane_m2s, 1, lane), scaled, constant(rows, float(count)))
        m2 = binary(m2, '+', correction)
        count += per_lane

    value = binary(binary(m2, '/', width), '+', eps)
    root = unary(value, 'sqrt %0')
    residual = fma('sqrt_residual', value, unary(root, 'neg_f %0'), root)
    rounded_root = binary(root, '+', binary(residual, '/', binary(root, '*', 2.)))
    reciprocal = unary(rounded_root, 'f1.0 / %0')
    # The VE division estimate can differ from IEEE FP32 by one bit.
    error = fma('reciprocal', constant(rows, 1.), unary(rounded_root, 'neg_f %0'), reciprocal)
    rstd = fma('reciprocal', reciprocal, error, reciprocal)

    def broadcast(name, axes):
        return layout(name, {'op': 'reshape', 'shape': axes}, {'op': 'expand', 'shape': (rows, width)},
                      {'op': 'reshape', 'shape': (rows * width,)})

    standardized = binary(binary(reshape(x, (rows * width,)), '-', broadcast(mean, (rows, 1))),
                          '*', broadcast(rstd, (rows, 1)))
    y = fma('affine', broadcast(bias, (1, width)), standardized, broadcast(weight, (1, width)))
    y = reshape(y, shape)
    stats = (*shape[:-1], 1)
    outputs = (y, reshape(mean, stats), reshape(rstd, stats))
    if surrounding:
        outputs += (unary(y, '%0', dtype='bfloat16'),)
    return OrderedLayerNormPlan(tensors, kernels, tuple(steps), inputs, outputs, float(eps))


def _source(spec):
    kind, attrs = spec['kind'], spec['attributes']
    shape = spec['output']
    if kind == 'layout':
        return build_layout(spec['inputs'][0], 'float32', attrs).dsl
    if kind == 'fma':
        from ..accurate_layer_norm import precision_probe_source
        return precision_probe_source(attrs['candidate'], shape[0])
    if kind == 'constant':
        from ..prepared_constants import build_prepared_constant
        return build_prepared_constant([], {'mode': 'full', 'shape': shape, 'dtype': 'float32', **attrs}).dsl

    axes = [f'A{i}' for i in range(len(shape))]
    typed = '[' + ', '.join(axes) + ']'
    out_dtype = 'bf16' if spec['dtype'] == 'bfloat16' else 'f32'
    target = typed + '/' + out_dtype
    bindings = ', '.join(f'{a}={n}' for a, n in zip(axes, shape))
    parameters = ', '.join(f'p{i}: {typed}/f32' for i in range(len(spec['inputs'])))
    assertions = ''.join(f'    assert {a} == {n}\n' for a, n in zip(axes, shape))
    args = [f'p{i}' for i in range(len(spec['inputs']))]
    packing, unpacking, packed_type = '', '', target
    if len(shape) > 1:
        bindings += f', Flat={prod(shape)}'
        parameters += ', Flat: Axis'
        assertions += f'    assert Flat == {prod(shape)}\n'
        packing = ''.join(f'    {arg}_flat: [Flat]/f32 = reshape({arg})\n' for arg in args)
        args = [f'{arg}_flat' for arg in args]
        packed_type = f'[Flat]/{out_dtype}'
        unpacking = f'    result: {target} = reshape(y)\n'
    reads = ''.join(f'        %{i} = read({arg})\n' for i, arg in enumerate(args))
    expression = attrs['expression']
    compute = '' if expression == '%0' else f'        %{len(spec["inputs"])} = ve.exec({expression})\n'
    tactic = 'TensorOperation' if not compute else 'Elementwise'
    return (f'def stage<{bindings}>({parameters}) -> {target}:\n{assertions}{packing}'
            f'    y: {packed_type} = tk.{tactic}(\n{reads}{compute}        write.to({packed_type})\n    )\n'
            f'{unpacking}    return {"result" if unpacking else "y"}\n')


def compile_ordered_layer_norm_plan(program, *, artifact_root):
    """Build the deduplicated standard FXBX plan without loading an NPU device."""
    from ..tcl_compiler import compile_source

    kernels, compatibility, compiler = {}, None, None
    for key, spec in program.kernels.items():
        inputs = [{'name': f'p{i}', 'shape': shape, 'dtype': 'float32', 'stride': list(_strides(shape)),
                   'kind': 'user_input', 'user_index': i} for i, shape in enumerate(spec['inputs'])]
        shape = spec['output']
        outputs = [{'name': 'y', 'shape': shape, 'dtype': spec['dtype'], 'stride': list(_strides(shape))}]
        contract = compile_source(_source(spec), {'inputs': inputs, 'outputs': outputs,
                                  'source_identity': {'kind': 'research-ordered-fp32-layer-norm', 'stage': key}},
                                  artifact_root=artifact_root).contract
        if compatibility is None:
            compatibility, compiler = contract['compatibility'], contract['compiler_identity']
        if (compatibility, compiler) != (contract['compatibility'], contract['compiler_identity']):
            raise ValueError('ordered stage SDK/compiler mismatch')
        kernels[key] = {name: contract[name] for name in ('edf_path', 'edf_sha256', 'abi', 'expected_num_fusion')}
        kernels[key]['execution_kind'] = 'static_value_preparation' if spec['kind'] == 'constant' else 'npu_compute'
    return {'schema': 'tclmachine.execution-plan.v1',
            'source_metadata': {'architecture': 'OrderedFp32LayerNorm'},
            'source_identity': {'kind': 'research-ordered-fp32-layer-norm', 'registration': False},
            'compatibility': compatibility, 'compiler_identity': compiler,
            'device_config': {'fusion': 8, 'mesh': 'single'}, 'kernels': kernels, 'tensors': program.tensors,
            'entries': {'forward': {'inputs': list(program.inputs), 'outputs': list(program.outputs),
                                    'steps': list(program.steps), 'state_updates': {}}}}
