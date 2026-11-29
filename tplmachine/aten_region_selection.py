"""Find bounded, single-output TCL regions in the admitted execution graph."""
from collections import Counter, defaultdict


def _tensor_contract(spec):
    return tuple(spec['shape']), spec['dtype'], tuple(spec['stride'])


def _compatible(region):
    """An alias or internal edge must carry exactly the same tensor contract."""
    specifications = {group['output']: _tensor_contract(group['output_spec'])
                      for group in region}
    for group in region:
        for name, spec in zip(group['operands'], group['specs'], strict=True):
            contract = _tensor_contract(spec)
            if specifications.setdefault(name, contract) != contract:
                return False
    return True


def _inside(scope, owner):
    return not owner or scope == owner or scope.startswith(owner + '.')


def _activation_edge(parent, child, scope, sink_scope):
    """A pure sigmoid/multiply pair may span sibling operator wrappers only."""
    if parent['kind'] != 'pointwise' or child['kind'] != 'pointwise':
        return False
    if (parent['pointwise'] != {'operation': 'sigmoid', 'attributes': {}}
            or child['pointwise'] != {'operation': 'mul', 'attributes': {}}
            or len(parent['operands']) != 1
            or sorted(child['operands']) != sorted([parent['operands'][0], parent['output']])):
        return False
    def owner(path):
        # ONNX adapters use slash paths; ordinary Torch modules use dots.
        separator = '/' if '/' in path else '.'
        return path.rsplit(separator, 1)[0] if separator in path else ''
    return bool(owner(scope)) and owner(scope) == owner(sink_scope)


def _regions(sink, parents, consumers, eligible, outputs, max_ops, scope_of, groups):
    """Grow backward only when all readers of a candidate intermediate are inside."""
    first = frozenset((sink,))
    pending, seen = [first], {first}
    scopes = scope_of or {}
    sink_scope = scopes.get(groups[sink]['output'])
    for region in pending:
        if len(region) > 1:
            yield tuple(sorted(region))
        if len(region) == max_ops:
            continue
        upstream = set().union(*(parents[i] for i in region)) - region
        for parent in sorted(upstream, reverse=True):
            value = groups[parent]['output']
            scope = scopes.get(value)
            if not eligible[parent] or value in outputs or consumers[value] - region:
                continue
            if scope and sink_scope and not (_inside(scope, sink_scope) or _inside(sink_scope, scope)):
                # A captured op in the owning module can join its sibling projections.
                owners = (scopes.get(groups[i]['output']) for i in region)
                if not (any(owner is not None and _inside(scope, owner) and _inside(sink_scope, owner)
                            for owner in owners)
                        or _activation_edge(groups[parent], groups[sink], scope, sink_scope)):
                    continue
            candidate = region | {parent}
            if candidate not in seen:
                seen.add(candidate)
                pending.append(candidate)


def select_regions(groups, outputs, resolve_name, build_region, *, allowed_kinds,
                   max_ops=8, max_candidates=512, scope_of=None, keep_alternatives=False):
    """Return ``(selections, report)`` for a topologically ordered group list.

    A selection is ``(original_indices, fused_group)``. Insert the replacement
    at its last index. The fused output and each operand use resolved bindings.
    ``outputs`` already contains resolved model and state outputs. The builder
    owns arithmetic and ABI admission, and returns None for unmatched regions.
    ``allowed_kinds`` may be a set of group kinds or a predicate over groups.
    When keep_alternatives is set, return the ranked candidates before overlap
    removal so the compiler can fall back to a smaller region after rejection.
    """
    if type(max_ops) is not int or not 2 <= max_ops <= 8:
        raise ValueError('partial fusion needs an operation limit in 2..8')
    if type(max_candidates) is not int or not 1 <= max_candidates <= 8192:
        raise ValueError('partial fusion needs a candidate limit in 1..8192')
    outputs = set(outputs)
    predicate = (allowed_kinds if callable(allowed_kinds)
                 else lambda group: group['kind'] in allowed_kinds)
    groups = [dict(group, operands=[resolve_name(n) for n in group['operands']]) for group in groups]
    # Multi-output and resident fragments can supply/consume values, but are
    # never swallowed by a single-output recipe (even one-output fragments),
    # unless the planner marks a one-output fragment the region emitter reproduces.
    eligible = [('outputs' not in group or group.get('region_swallowable') is True
                 and list(group['outputs']) == [group['output']]) and predicate(group) for group in groups]
    producer = {value: i for i, group in enumerate(groups)
                for value in (group['outputs'] if 'outputs' in group else (group['output'],))}
    consumers = defaultdict(set)
    parents = []
    for i, group in enumerate(groups):
        inputs = group['operands']
        for name in inputs:
            consumers[name].add(i)
        parents.append({producer[name] for name in inputs if name in producer and producer[name] < i})

    candidates = []
    patterns, recipe_counts = Counter(), Counter()
    examined = 0
    truncated = False
    for sink, group in enumerate(groups):
        if not eligible[sink]:
            continue
        for indices in _regions(sink, parents, consumers, eligible, outputs, max_ops, scope_of, groups):
            if examined == max_candidates:
                truncated = True
                break
            examined += 1
            region = [groups[i] for i in indices]
            if not _compatible(region):
                continue
            replacement = build_region(region, [group['output']])
            if replacement is None:
                continue
            # Frequency is reported for operations and for fully specialized
            # recipes. Only the latter may share a compiled kernel.
            pattern = tuple(node['op'] for node in replacement['region']['nodes'])
            patterns[pattern] += 1
            recipe_counts[replacement['key']] += 1
            candidates.append((indices, replacement))
        if truncated:
            break

    def priority(candidate):
        indices, fused = candidate
        saved = len(indices) - 1
        return -saved, -recipe_counts[fused['key']], indices

    used = set()
    selected = []
    ranked = sorted(candidates, key=priority)
    for indices, replacement in ranked:
        if used.isdisjoint(indices):
            selected.append((indices, replacement))
            used.update(indices)
    selected.sort(key=lambda x: x[0][-1])
    return (ranked if keep_alternatives else selected), {
        'examined': examined,
        'admitted': len(candidates),
        'truncated': truncated,
        'distinct_recipes': len(recipe_counts),
        'selected_occurrences': len(selected),
        'estimated_launches_removed': sum(len(indices) - 1 for indices, _ in selected),
        'patterns': [{'ops': list(ops), 'occurrences': count}
                     for ops, count in patterns.most_common(24)],
        'repeated_recipes': [{'key': key, 'occurrences': count}
                             for key, count in recipe_counts.most_common(24) if count > 1],
    }
