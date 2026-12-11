"""Retain producer graph provenance outside the immutable runtime archive."""
from hashlib import sha256
import json
from pathlib import Path


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def plan_identity(plan):
    return digest({'kernels': {k: v['edf_sha256'] for k, v in plan['kernels'].items()},
                   'entries': plan['entries'], 'source_identity': plan.get('source_identity')})


def retain_mapping(output, plan, ep, groups, names, records):
    """Capture actual group membership; never infer it from similar node names."""
    nodes = []
    for node in ep.graph.nodes:
        value = node.meta.get('val')
        stack = node.meta.get('nn_module_stack') or {}
        scopes = [v[0] for v in stack.values() if isinstance(v, (list, tuple)) and v]
        nodes.append({'name': node.name, 'op': node.op, 'target': str(node.target),
                      'inputs': [n.name for n in node.all_input_nodes],
                      'scope': scopes[-1] if scopes else '',
                      'shape': [str(s) for s in value.shape] if hasattr(value, 'shape') else None,
                      'dtype': str(value.dtype) if hasattr(value, 'dtype') else None,
                      'source': str(node.meta.get('stack_trace') or '')[-6000:]})
    # Reach backwards from each actual group output, stopping at its declared inputs.
    by_name = {n.name: n for n in ep.graph.nodes}
    regions = []
    retained_sources = set()
    for group in groups:
        boundaries = set(group['operands'])
        boundaries.update(n for n, target in names.items() if target in boundaries)
        visited = set()
        def visit(name):
            if name in boundaries or name in visited or name not in by_name:
                return
            node = by_name[name]
            if node.op != 'call_function':
                return
            visited.add(name)
            for item in node.all_input_nodes:
                visit(item.name)
        for name in group.get('outputs', [group['output']]):
            visit(name.split(':')[0])
        record = records[group['key']]
        source = record.get('graph_metadata')
        for step in group.get('inspection_steps', [{'kernel': group['key'], 'outputs': group.get('outputs', [group['output']])}]):
            key = step['kernel']
            regions.append({'kernel': key, 'kind': group['kind'], 'outputs': step['outputs'],
                            'original_nodes': [n['name'] for n in nodes if n['name'] in visited],
                            'mapping_basis': 'EDF fragment within producer region' if 'fragment' in record else 'producer group boundaries over prepared ATen graph',
                            'edf_sha256': plan['kernels'][key]['edf_sha256'],
                            'tcl': source if isinstance(source, str) and key not in retained_sources else None,
                            'fragment': 'fragment' in record})
            retained_sources.add(key)
    payload = {'schema': 'furyno5.inspector-map.v1', 'plan_identity': plan_identity(plan),
               'graph_stage': 'prepared ATen graph after producer rewrites',
               'nodes': nodes, 'regions': regions}
    Path(str(output) + '.inspector.json').write_text(json.dumps(payload, ensure_ascii=False))


def retain_program_mapping(output, plan, parts):
    nodes, regions = [], []
    for entry, source, tensors, kernels in parts:
        path = Path(str(source) + '.inspector.json')
        if not path.is_file():
            continue
        mapping = json.loads(path.read_text())
        prefix = entry + ':'
        for node in mapping['nodes']:
            nodes.append({**node, 'name': prefix + node['name'],
                          'inputs': [prefix + n for n in node['inputs']]})
        for region in mapping['regions']:
            if region['kernel'] not in kernels:
                continue
            regions.append({**region, 'kernel': kernels[region['kernel']],
                            'outputs': [tensors[n] for n in region['outputs'] if n in tensors],
                            'original_nodes': [prefix + n for n in region['original_nodes']]})
    Path(str(output) + '.inspector.json').write_text(json.dumps({
        'schema': 'furyno5.inspector-map.v1', 'plan_identity': plan_identity(plan),
        'graph_stage': 'prepared ATen graph; nodes qualified by named entry',
        'nodes': nodes, 'regions': regions}, ensure_ascii=False))
