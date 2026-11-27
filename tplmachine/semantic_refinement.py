"""Pure metadata refinement of rejected semantic regions; no compiler calls."""

from copy import deepcopy
from hashlib import sha256
import json


def refine_module_regions(exported, regions, failed_names):
    """Split only named failures at complete immediate descendant module scopes.

    Unscoped interior operations stay inside a complete scope's interval;
    gaps between scopes remain explicit regions. Ambiguous/reentered scopes
    and incomplete coverage fail closed without modifying the graph or input.
    """
    operations = [n for n in exported.graph.nodes
                  if n.op in ('call_function', 'call_method')]
    ids = [n.name for n in operations]
    names = [r['name'] for r in regions]
    failed = set(failed_names)
    if len(set(ids)) != len(ids) or len(set(names)) != len(names):
        raise ValueError('Duplicate operation or region names')
    if not failed.issubset(names):
        raise ValueError('Unknown failed region name')

    def validate(rows):
        if any(not r['node_ids'] for r in rows):
            raise ValueError('Empty region')
        if [n for r in rows for n in r['node_ids']] != ids:
            raise ValueError('Regions must cover operations exactly once in order')

    validate(regions)
    paths = []
    for node in operations:
        stack = node.meta.get('nn_module_stack', {})
        if not isinstance(stack, dict):
            raise ValueError('Invalid module metadata')
        values = []
        for entry in stack.values():
            if not isinstance(entry, (tuple, list)) or not entry or not isinstance(entry[0], str):
                raise ValueError('Invalid module path metadata')
            values.append(entry[0])
        paths.append(values)

    result, offset = [], 0
    for region in regions:
        end = offset + len(region['node_ids'])
        if region['name'] not in failed:
            result.append(deepcopy(region))
            offset = end
            continue
        parents = region.get('blocks') or region.get('scopes')
        if (not parents or len(set(parents)) != len(parents)
                or any(not isinstance(p, str) or not p for p in parents)):
            raise ValueError('Cannot refine without parent module scopes')
        if any(a != b and b.startswith(a + '.') for a in parents for b in parents):
            raise ValueError('Overlapping parent scopes')
        for index, row in enumerate(paths):
            if not offset <= index < end and any(
                    path == parent or path.startswith(parent + '.')
                    for path in row for parent in parents):
                raise ValueError('Incomplete parent scope')
        spans, labels = {}, []
        for index, node_paths in enumerate(paths):
            children = set()
            for parent in parents:
                for path in node_paths:
                    if path.startswith(parent + '.'):
                        child = parent + '.' + path[len(parent) + 1:].split('.')[0]
                        children.add(child)
            if len(children) > 1:
                raise ValueError('Overlapping child scopes')
            child = next(iter(children), None)
            labels.append(child)
            if child:
                span = spans.setdefault(child, [index, index])
                span[1] = index
        if any(not any(path == p or path.startswith(p + '.')
                       for row in paths[offset:end] for path in row) for p in parents):
            raise ValueError('Missing parent module metadata')
        intervals = sorted((lo, hi, child) for child, (lo, hi) in spans.items())
        cursor, pieces = offset, []
        for lo, hi, child in intervals:
            if hi < offset or lo >= end:
                continue
            if lo < offset or hi >= end or lo < cursor:
                raise ValueError('Incomplete or interleaved child scope')
            # A parent/other module between two visits proves scope reentry.
            if any(labels[i] != child and paths[i] for i in range(lo, hi + 1)):
                raise ValueError('Reentered child scope')
            if lo > cursor:
                pieces.append((cursor, lo, []))
            pieces.append((lo, hi + 1, [child]))
            cursor = hi + 1
        if cursor < end:
            pieces.append((cursor, end, []))
        if len(pieces) < 2 or not any(scopes for _, _, scopes in pieces):
            raise ValueError('Cannot refine into smaller complete child scopes')
        for lo, hi, scopes in pieces:
            node_ids = ids[lo:hi]
            digest = sha256(json.dumps(node_ids, separators=(',', ':')).encode()).hexdigest()
            result.append(dict(name='semantic_' + digest, node_ids=node_ids,
                               scopes=scopes, parent_name=region['name']))
        offset = end
    validate(result)
    if len({r['name'] for r in result}) != len(result):
        raise ValueError('Refined region name collision')
    return result
