"""Build an executable, typed vISA plan for a trusted static torch.export graph."""

from collections import Counter
from hashlib import sha256
from math import prod
import os
from pathlib import Path
import re

from .io import InputError
from .visa_v2 import Gemm, SCHEMA as GEMM_SCHEMA


SCHEMA = 'furyno5.visa-graph.v1'
NUMERIC_CONTRACT = 'finite_bf16_numeric_zero_equivalent'
TENSOR_BYTES = {'bf16': 2, 'fp32': 4, 'int32': 4, 'int64': 8, 'bool': 1}
METADATA_ASSERT_TARGET = 'aten._assert_tensor_metadata.default'


def plan_export(path, *, fuse=True):
    """Return a JSON-safe execution plan and the immutable lifted tensors."""
    import torch

    with Path(path).open('rb') as stream:
        before = os.fstat(stream.fileno())
        fingerprint = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            fingerprint.update(block)
        stream.seek(0)
        program = torch.export.load(stream)
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise InputError('Exported capture changed while being read')
    plan, constants = plan_program(program, fuse=fuse)
    plan['source_export_sha256'] = fingerprint.hexdigest()
    return plan, constants


def plan_program(program, *, fuse=True):
    import torch
    from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
    from .visa_row_gather import RowGather

    dtypes = {torch.bfloat16: 'bf16', torch.float32: 'fp32', torch.int32: 'int32',
              torch.int64: 'int64', torch.bool: 'bool'}
    assert_metadata = torch.ops.aten._assert_tensor_metadata.default

    def metadata(tensor, name):
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype not in dtypes
                or any(type(dim) is not int or dim <= 0 for dim in tensor.shape)
                or not tensor.is_contiguous() or tensor.storage_offset() != 0):
            raise InputError(f'{name} requires a supported dtype and static contiguous tensor storage')
        return {'shape': list(tensor.shape), 'dtype': dtypes[tensor.dtype]}

    def metadata_assertion(node, values):
        positional_fields = ('a', 'size', 'stride', 'dtype')
        fields = dict(zip(positional_fields, node.args))
        if (len(node.args) > len(positional_fields) or node.users
                or any(key in fields or key not in (*positional_fields, 'device', 'layout')
                       for key in node.kwargs)):
            raise InputError(f'{node.name} has unsupported tensor metadata assertion fields or uses')
        fields.update(node.kwargs)
        operand = fields.get('a')
        if not isinstance(operand, torch.fx.Node) or operand.name not in values:
            raise InputError(f'{node.name} requires a registered tensor operand')
        capture = operand.meta.get('val')
        binding = values[operand.name]
        if metadata(capture, operand.name) != {key: binding[key] for key in ('shape', 'dtype')}:
            raise InputError(f'{node.name} has inconsistent registered tensor metadata')

        shape = binding['shape']
        stride = [prod(shape[axis + 1:]) for axis in range(len(shape))]
        checked = {}
        for key, expected, observed in (('size', shape, capture.shape), ('stride', stride, capture.stride())):
            value = fields.get(key)
            if value is not None:
                if (not isinstance(value, (tuple, list)) or any(type(item) is not int for item in value)
                        or list(value) != expected or tuple(value) != tuple(observed)):
                    raise InputError(f'{node.name} {key} assertion differs from the static dense tensor ABI')
                checked[key] = list(value)
        dtype = fields.get('dtype')
        if dtype is not None:
            if dtype is not capture.dtype:
                raise InputError(f'{node.name} dtype assertion differs from the static dense tensor ABI')
            checked['dtype'] = binding['dtype']
        device = fields.get('device')
        if device is not None:
            if not isinstance(device, torch.device) or device != torch.device('cpu') or device != capture.device:
                raise InputError(f'{node.name} device assertion requires a matching CPU capture annotation')
            checked['device'] = 'cpu'
        layout = fields.get('layout')
        if layout is not None:
            if layout is not torch.strided or layout is not capture.layout:
                raise InputError(f'{node.name} layout assertion requires matching strided tensor storage')
            checked['layout'] = 'strided'
        return {'id': node.name, 'target': METADATA_ASSERT_TARGET, 'inputs': [operand.name],
                'static_checks': checked}

    in_spec, out_spec = program.call_spec.in_spec, program.call_spec.out_spec
    if in_spec is None or in_spec.type is not tuple or len(in_spec.children()) != 2:
        raise InputError('Expected a flat positional tensor input signature')
    positional, kwargs = in_spec.children()
    if (positional.type is not tuple or any(not child.is_leaf() for child in positional.children())
            or kwargs.type is not dict or kwargs.children()):
        raise InputError('Expected a flat positional tensor input signature')
    if out_spec is None or (not out_spec.is_leaf() and (
            out_spec.type is not tuple or any(not child.is_leaf() for child in out_spec.children()))):
        raise InputError('Expected one tensor or a flat tuple of tensors as model output')
    if program.range_constraints:
        raise InputError('Dynamic export constraints require a separate static capture for vISA')

    signature = program.graph_signature
    graph = list(program.graph.nodes)
    input_specs = signature.input_specs
    output_specs = signature.output_specs
    placeholders = graph[:len(input_specs)]
    operations = graph[len(input_specs):-1]
    if (not graph or any(node.op != 'placeholder' for node in placeholders)
            or not operations or graph[-1].op != 'output'):
        raise InputError('Expected a nonempty stateless FX graph with leading tensor inputs')
    if any(not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]{0,127}', node.name) for node in graph):
        raise InputError('Graph value names must be portable identifiers of at most 128 characters')

    results = graph[-1].args
    if (len(results) != 1 or not isinstance(results[0], (tuple, list)) or not results[0]
            or len(results[0]) != len(output_specs)):
        raise InputError('Invalid flattened tensor outputs in export graph')
    outputs = []
    for node, spec in zip(results[0], output_specs, strict=True):
        if (not isinstance(node, torch.fx.Node) or not isinstance(spec.arg, TensorArgument)
                or spec.arg.name != node.name or spec.kind != OutputKind.USER_OUTPUT):
            raise InputError('Graph outputs must be user tensors without mutation or alias update')
        outputs.append(node.name)
    if len(outputs) != len(set(outputs)):
        raise InputError('Repeated output tensor IDs require a positional output ABI')

    live = set(results[0]) | {node for node in operations if node.is_impure() or node.target == assert_metadata}
    for node in reversed(operations):
        if node in live:
            live.update(node.all_input_nodes)
    values, constants, inputs, provenance = {}, {}, [], []
    for node, spec in zip(placeholders, input_specs, strict=True):
        if spec.kind != InputKind.USER_INPUT and node not in live:
            continue
        if not isinstance(spec.arg, TensorArgument) or spec.arg.name != node.name:
            raise InputError(f'{node.name} is not an exported tensor binding')
        name = node.name
        expected = metadata(node.meta.get('val'), name)
        binding = {**expected, 'source': 'input'}
        if spec.kind == InputKind.USER_INPUT:
            inputs.append(name)
        elif spec.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR):
            tensor = program.state_dict.get(spec.target)
            if tensor is None:
                tensor = program.constants.get(spec.target)
            if metadata(tensor, name) != expected or tensor.device.type != 'cpu':
                raise InputError(f'{name} must match its lifted CPU tensor binding')
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise InputError(f'{name} contains non-finite lifted weights')
            constants[name] = tensor.detach()
            binding.update(source='constant', parameter=spec.target)
        else:
            raise InputError(f'{name} uses unsupported input kind {spec.kind.name}')
        values[name] = binding
        provenance.append({'id': name, 'target': 'placeholder', 'inputs': []})
    if len(inputs) != len(positional.children()):
        raise InputError('Positional inputs must each bind one tensor')

    # shortcut: each materialized kernel has one output until the native graph runner handles tuples.
    folded = set()
    steps = []
    for node in operations:
        if node not in live:
            continue
        if node.op == 'call_function' and node.target == assert_metadata:
            provenance.append(metadata_assertion(node, values))
            continue
        if node.op != 'call_function' or node.kwargs:
            raise InputError(f'{node.name} has unsupported FX operation {node.op} or keyword arguments')
        name = node.name
        provenance.append({'id': name, 'target': str(node.target),
                           'inputs': [arg.name for arg in node.args if isinstance(arg, torch.fx.Node)]})
        if node in folded:
            continue
        if node.target == torch.ops.aten.embedding.default:
            if (not 2 <= len(node.args) <= 5
                    or len(node.args) > 2 and type(node.args[2]) is not int
                    or any(argument is not False for argument in node.args[3:])):
                raise InputError(f'{name} requires inference embedding arguments')
            operands = node.args[:2]
            if any(not isinstance(arg, torch.fx.Node) or arg.name not in values for arg in operands):
                raise InputError(f'{name} has an undefined or non-tensor operand')
            table, indices = (arg.name for arg in operands)
            table_value, ids_value = values[table], values[indices]
            if (len(table_value['shape']) != 2 or ids_value['dtype'] not in ('int32', 'int64')
                    or ids_value['source'] == 'kernel'):
                raise InputError(f'{name} requires a dense row table and externally bound I32 or I64 indices')
            try:
                lookup = RowGather(*table_value['shape'], prod(ids_value['shape']), table_value['dtype'])
            except InputError as error:
                raise InputError(f'{name} cannot use the vISA row gather: {error}') from error
            expected = {'shape': [*ids_value['shape'], lookup.width], 'dtype': lookup.dtype}
            if metadata(node.meta.get('val'), name) != expected:
                raise InputError(f'{name} has inconsistent embedding output metadata')
            values[name] = {**expected, 'source': 'kernel'}
            steps.append({'id': f'kernel_{len(steps)}', 'op': 'embedding', 'inputs': [table, indices],
                          'output': name, 'nodes': [name], 'release': []})
            continue
        if node.target == torch.ops.aten.relu.default:
            raise InputError(f'{name} requires an unshared linear producer and enabled ReLU fusion')
        if (node.target != torch.ops.aten.linear.default or len(node.args) not in (2, 3)
                or (len(node.args) == 3 and node.args[2] is not None)):
            raise InputError(f'{name} uses unsupported target or bias: {node.target}')
        args = node.args[:2]
        if any(not isinstance(arg, torch.fx.Node) or arg.name not in values for arg in args):
            raise InputError(f'{name} has an undefined or non-tensor operand')
        a, b = [arg.name for arg in args]
        lhs, rhs = values[a], values[b]
        if lhs['dtype'] != 'bf16' or rhs['dtype'] != 'bf16' or not lhs['shape'] or len(rhs['shape']) != 2:
            raise InputError(f'{name} requires BF16 activations and a rank-two weight')
        m, k = prod(lhs['shape'][:-1]), lhs['shape'][-1]
        n, rhs_k = rhs['shape']
        output_metadata = {'shape': [*lhs['shape'][:-1], n], 'dtype': 'bf16'}
        if rhs_k != k or metadata(node.meta.get('val'), name) != output_metadata:
            raise InputError(f'{name} has inconsistent GEMM input and output shape metadata')
        try:
            Gemm.parse({'schema': GEMM_SCHEMA, 'operation': 'gemm', 'm': m, 'n': n, 'k': k,
                        'dtype': 'bf16', 'rhs_layout': 'nk'})
        except InputError as exc:
            raise InputError(f'{name} cannot use the admitted vISA mappings: {exc}') from exc

        output = node
        epilogue = 'none'
        region = [name]
        users = [user for user in node.users if user in live or user.op == 'output']
        if fuse and len(users) == 1:
            consumer = users[0]
            if (consumer.op == 'call_function' and consumer.target == torch.ops.aten.relu.default
                    and consumer.args == (node,) and not consumer.kwargs):
                if metadata(consumer.meta.get('val'), consumer.name) != output_metadata:
                    raise InputError(f'{consumer.name} changes the shape of the proposed fused region')
                output = consumer
                epilogue = 'relu'
                region.append(consumer.name)
                folded.add(consumer)
        values[output.name] = {**output_metadata, 'source': 'kernel'}
        steps.append({'id': f'kernel_{len(steps)}', 'op': 'gemm', 'epilogue': epilogue,
                      'inputs': [a, b], 'output': output.name, 'nodes': region,
                      'gemm': {'m': m, 'n': n, 'k': k}, 'release': []})

    if not steps or any(name not in values for name in outputs):
        raise InputError('Each graph output must have a live vISA tensor binding')
    provenance.append({'id': graph[-1].name, 'target': 'output', 'inputs': outputs})
    uses = Counter(outputs)
    for step in steps:
        uses.update(step['inputs'])
    for step in steps:
        uses.subtract(step['inputs'])
        step['release'] = [name for name in dict.fromkeys([*step['inputs'], step['output']])
                           if uses[name] == 0 and values[name]['source'] == 'kernel']
    return {'schema': SCHEMA, 'numeric_contract': NUMERIC_CONTRACT, 'inputs': inputs, 'outputs': outputs,
            'output_structure': 'tensor' if out_spec.is_leaf() else 'tuple', 'values': values,
            'nodes': provenance, 'steps': steps}, constants


def tcl_baseline(plan):
    """Emit one literal TCL region over the original FX operators and exact ABI."""
    if (any(step['op'] != 'gemm' for step in plan['steps'])
            or any(value['dtype'] != 'bf16' or len(value['shape']) != 2 for value in plan['values'].values())):
        raise InputError('The literal TCL comparator requires two-dimensional BF16 projections')
    from .tcl_region import emit_region

    shapes = {name: value['shape'] for name, value in plan['values'].items()}
    for step in plan['steps']:
        if step['epilogue'] == 'relu':
            shapes[step['nodes'][0]] = shapes[step['output']]
    tensors = {name: {'shape': dims, 'dtype': 'bfloat16', 'stride': [dims[1], 1]}
               for name, dims in shapes.items()}
    operators = {'aten.linear.default': 'linear', 'aten.relu.default': 'relu'}
    nodes = [{'op': operators[row['target']], 'inputs': row['inputs'], 'output': row['id']}
             for row in plan['nodes'] if row['target'] not in ('placeholder', 'output', METADATA_ASSERT_TARGET)]
    inputs = [*plan['inputs'], *(name for name, value in plan['values'].items() if value['source'] == 'constant')]
    try:
        return emit_region({'tensors': tensors, 'inputs': inputs, 'nodes': nodes, 'outputs': plan['outputs']})
    except ValueError as error:
        raise InputError(f'TCL comparison region unavailable: {error}') from error
