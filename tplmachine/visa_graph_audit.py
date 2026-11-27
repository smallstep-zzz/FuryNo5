"""Observe a trusted torch.export graph independently of vISA planner admission."""

from collections import Counter
from math import prod
from pathlib import Path

from .io import InputError, digest, file_digest
from .visa_graph import plan_program


SCHEMA = 'furyno5.visa-graph-audit.v1'


def audit_export(path):
    """Report CPU-side graph metadata and the production planner's admission result."""
    import torch

    path = Path(path).resolve(strict=True)
    program = torch.export.load(path)
    return {
        'schema': SCHEMA,
        'capture_sha256': file_digest(path),
        **_audit_program(program),
    }


def _audit_program(program):
    import torch
    from torch.utils._pytree import tree_leaves

    def dimension(value):
        return value if type(value) is int else str(value)

    def tensors(node):
        if node is None:
            return []
        rows = []
        for value in tree_leaves(node.meta.get('val')):
            if not isinstance(value, torch.Tensor):
                continue
            shape = [dimension(size) for size in value.shape]
            stride = ([dimension(size) for size in value.stride()]
                      if value.layout == torch.strided else None)
            rows.append({
                'dtype': str(value.dtype).removeprefix('torch.'),
                'rank': len(shape), 'shape': shape, 'stride': stride,
                'logical_bytes': (prod(shape) * value.element_size()
                                  if all(type(size) is int for size in shape) else None),
            })
        return rows

    try:
        plan, _ = plan_program(program)
    except InputError as error:
        admission = {'status': 'rejected', 'first_error': str(error)}
    else:
        admission = {'status': 'admitted', 'steps': len(plan['steps']),
                     'numeric_contract': plan['numeric_contract']}

    nodes = list(program.graph.nodes)
    by_name = {node.name: node for node in nodes}
    metadata = {node.name: tensors(node) for node in nodes}

    def binding(spec):
        name = getattr(spec.arg, 'name', None)
        return {'name': name, 'kind': spec.kind.name, 'target': spec.target,
                'tensors': metadata.get(name, [])}

    bindings = [binding(spec) for spec in program.graph_signature.input_specs]
    outputs = [binding(spec) for spec in program.graph_signature.output_specs]
    input_abi = [row for row in bindings if row['kind'] == 'USER_INPUT']
    state = [row for row in bindings if row['kind'] != 'USER_INPUT']
    state_families = {}
    for row in state:
        for tensor in row['tensors']:
            key = (row['kind'], tensor['dtype'], tensor['rank'])
            family = state_families.setdefault(key, {
                'kind': key[0], 'dtype': key[1], 'rank': key[2], 'count': 0,
                'known_logical_bytes': 0, 'unknown_size_count': 0,
                'example': {'name': row['name'], 'target': row['target'], **tensor},
            })
            family['count'] += 1
            byte_count = tensor['logical_bytes']
            if byte_count is None:
                family['unknown_size_count'] += 1
            else:
                family['known_logical_bytes'] += byte_count

    def observation(node):
        return {'name': node.name, 'target': str(node.target), 'outputs': metadata[node.name],
                'inputs': [{'name': value.name, 'tensors': metadata[value.name]}
                           for value in node.all_input_nodes]}

    operations = [node for node in nodes if node.op in ('call_function', 'call_method', 'call_module')]
    by_target = {}
    operator_ranks = Counter()
    for node in operations:
        target = str(node.target)
        family = by_target.setdefault(target, {'count': 0, 'outputs': Counter(), 'first_node': node.name})
        family['count'] += 1
        for tensor in metadata[node.name]:
            key = (tensor['dtype'], tensor['rank'])
            family['outputs'][key] += 1
            operator_ranks[key] += 1

    def type_counts(counter):
        return [{'dtype': dtype, 'rank': rank, 'count': count}
                for (dtype, rank), count in sorted(counter.items())]

    families = [{'target': target, 'count': row['count'],
                 'output_types': type_counts(row['outputs']),
                 'first': observation(by_name[row['first_node']])}
                for target, row in sorted(by_target.items(), key=lambda item: (-item[1]['count'], item[0]))]
    return {
        'scope': 'CPU export metadata and planner admission; no compiler or device execution',
        'graph_sha256': digest({
            'nodes': [{'format': node.format_node(), 'tensors': metadata[node.name]} for node in nodes],
            'inputs': bindings, 'outputs': outputs,
            'range_constraints': {str(key): str(value) for key, value in program.range_constraints.items()},
        }),
        'admission': admission,
        'counts': {'graph_nodes': len(nodes), 'operations': len(operations), 'operator_targets': len(families),
                   'user_inputs': len(input_abi), 'outputs': len(outputs), 'lifted_bindings': len(state),
                   'operations_without_observed_tensor_output': sum(not metadata[node.name] for node in operations)},
        'input_abi': input_abi,
        'output_abi': outputs,
        'range_constraints': {str(key): str(value) for key, value in program.range_constraints.items()},
        'state': {'binding_kinds': dict(sorted(Counter(row['kind'] for row in state).items())),
                  'tensor_families': [state_families[key] for key in sorted(state_families)]},
        'observed_result_types': type_counts(operator_ranks),
        'observed_operator_families': families,
        'first_operations': [observation(node) for node in operations[:12]],
    }
