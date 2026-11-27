"""Build an executable, typed vISA plan for a trusted static torch.export graph."""

from collections import Counter
import re

from .io import InputError, file_digest
from .visa_v2 import Gemm, SCHEMA as GEMM_SCHEMA


SCHEMA = 'furyno5.visa-graph.v1'
NUMERIC_CONTRACT = 'finite_bf16_numeric_zero_equivalent'


def plan_export(path, *, fuse=True):
    """Return a JSON-safe execution plan and the immutable lifted tensors."""
    import torch

    plan, constants = plan_program(torch.export.load(path), fuse=fuse)
    plan['source_export_sha256'] = file_digest(path)
    return plan, constants


def plan_program(program, *, fuse=True):
    import torch
    from torch.export.graph_signature import InputKind, OutputKind, TensorArgument

    def shape(tensor, name):
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16 or tensor.ndim != 2
                or any(type(dim) is not int or not 16 <= dim <= 1024 for dim in tensor.shape)
                or tuple(tensor.stride()) != (tensor.shape[1], 1) or tensor.storage_offset() != 0):
            raise InputError(f'{name} requires a static dense rank-two BF16 tensor with dimensions 16..1024')
        return list(tensor.shape)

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

    values, constants, inputs, provenance = {}, {}, [], []
    for node, spec in zip(placeholders, input_specs, strict=True):
        if not isinstance(spec.arg, TensorArgument) or spec.arg.name != node.name:
            raise InputError(f'{node.name} is not an exported tensor binding')
        name = node.name
        binding = {'shape': shape(node.meta.get('val'), name), 'dtype': 'bf16', 'source': 'input'}
        if spec.kind == InputKind.USER_INPUT:
            inputs.append(name)
        elif spec.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR):
            tensor = program.state_dict.get(spec.target)
            if tensor is None:
                tensor = program.constants.get(spec.target)
            if shape(tensor, name) != binding['shape'] or tensor.device.type != 'cpu':
                raise InputError(f'{name} must match its lifted CPU tensor binding')
            if not bool(torch.isfinite(tensor).all()):
                raise InputError(f'{name} contains non-finite lifted weights')
            constants[name] = tensor.detach()
            binding.update(source='constant', parameter=spec.target)
        else:
            raise InputError(f'{name} uses unsupported input kind {spec.kind.name}')
        values[name] = binding
        provenance.append({'id': name, 'target': 'placeholder', 'inputs': []})
    if len(inputs) != len(positional.children()):
        raise InputError('Positional inputs must each bind one tensor')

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

    # shortcut: each materialized kernel has one output until the native graph runner handles tuples.
    folded = set()
    steps = []
    for node in operations:
        if node.op != 'call_function' or node.kwargs:
            raise InputError(f'{node.name} has unsupported FX operation {node.op} or keyword arguments')
        name = node.name
        provenance.append({'id': name, 'target': str(node.target),
                           'inputs': [arg.name for arg in node.args if isinstance(arg, torch.fx.Node)]})
        if node in folded:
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
        m, k = values[a]['shape']
        n, rhs_k = values[b]['shape']
        if rhs_k != k or shape(node.meta.get('val'), name) != [m, n]:
            raise InputError(f'{name} has inconsistent GEMM input and output shape metadata')
        try:
            Gemm.parse({'schema': GEMM_SCHEMA, 'operation': 'gemm', 'm': m, 'n': n, 'k': k,
                        'dtype': 'bf16', 'rhs_layout': 'nk'})
        except InputError as exc:
            raise InputError(f'{name} cannot use the admitted vISA mappings: {exc}') from exc

        output = node
        epilogue = 'none'
        region = [name]
        if fuse and len(node.users) == 1:
            consumer = next(iter(node.users))
            if (consumer.op == 'call_function' and consumer.target == torch.ops.aten.relu.default
                    and consumer.args == (node,) and not consumer.kwargs):
                if shape(consumer.meta.get('val'), consumer.name) != [m, n]:
                    raise InputError(f'{consumer.name} changes the shape of the proposed fused region')
                output = consumer
                epilogue = 'relu'
                region.append(consumer.name)
                folded.add(consumer)
        values[output.name] = {'shape': [m, n], 'dtype': 'bf16', 'source': 'kernel'}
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
    from .tcl_region import emit_region

    shapes = {name: value['shape'] for name, value in plan['values'].items()}
    for step in plan['steps']:
        if step['epilogue'] == 'relu':
            shapes[step['nodes'][0]] = shapes[step['output']]
    tensors = {name: {'shape': dims, 'dtype': 'bfloat16', 'stride': [dims[1], 1]}
               for name, dims in shapes.items()}
    operators = {'aten.linear.default': 'linear', 'aten.relu.default': 'relu'}
    nodes = [{'op': operators[row['target']], 'inputs': row['inputs'], 'output': row['id']}
             for row in plan['nodes'] if row['target'] not in ('placeholder', 'output')]
    inputs = [*plan['inputs'], *(name for name, value in plan['values'].items() if value['source'] == 'constant')]
    try:
        return emit_region({'tensors': tensors, 'inputs': inputs, 'nodes': nodes, 'outputs': plan['outputs']})
    except ValueError as error:
        raise InputError(f'TCL comparison region unavailable: {error}') from error
