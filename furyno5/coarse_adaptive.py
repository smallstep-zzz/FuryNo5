"""Start whole; replace one evidenced failed leaf with two semantic children.

Graph partitions are compiler submissions, never EDF-internal tiles. Compilation
and its binary history do not establish numerical/NPU/performance acceptance.
"""
from hashlib import sha256
import json
import os
from pathlib import Path

from .io import write_json


def _tail(path):
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size-4096))
        return stream.read().decode(errors='replace')


# Shape-only/selection ops an exporter may emit ahead of the previous module (Qwen-Image DiT modulation chunks).
SHAPE_ONLY = frozenset(('narrow', 'slice', 'select', 'unsqueeze', 'squeeze', 'view', 'reshape', 'expand',
                        'eq', 'where', '_assert_tensor_metadata', '<built-in function getitem>'))


# Ops the vector engine chains onto a contraction: a cut between the two costs a write and a read of the whole tensor.
ELEMENTWISE = frozenset(('relu', 'gelu', 'silu', 'sigmoid', 'tanh', 'leaky_relu', 'mish', 'hardswish', 'add', 'sub',
                         'mul', 'div', 'pow', 'sqrt', 'rsqrt', 'exp', 'neg', 'clamp', 'dropout', 'to'))
CONTRACTION = frozenset(('linear', 'matmul', 'mm', 'bmm', 'einsum', 'conv1d', 'conv2d', 'conv3d', 'convolution',
                         'scaled_dot_product_attention'))


def inside_split_layer(rows):
    """Positions that would put pieces of one split layer (or the cat joining them) into different EDFs.

    Never allowed: the pieces are one layer, and handing them between EDFs is pure run-time loss.
    """
    spans, piece = {}, {}
    for i, row in enumerate(rows):
        path = (row.get('modules') or [''])[-1]
        keys = [path.rsplit('.split_chunk_', 1)[0]] if '.split_chunk_' in path else []
        for key in keys:
            piece[row.get('name', i)] = key
        if row.get('op') == 'cat':
            keys += [piece[name] for name in row.get('inputs', ()) if name in piece]
        for key in keys:
            spans[key] = (spans.get(key, (i, i))[0], i)
    return {p for first, last in spans.values() for p in range(first+1, last+1)}


def _edges(rows):
    index = {row['name']: i for i, row in enumerate(rows)}
    feeds = [sorted({index[n] for n in row.get('inputs', ()) if n in index}) for row in rows]
    users = [[] for _ in rows]
    for i, sources in enumerate(feeds):
        for source in sources:
            users[source].append(i)
    return feeds, users


def _inside(spans):
    return {p for first, last in spans for p in range(first+1, last+1)}


DENSE_OPS = CONTRACTION - {'scaled_dot_product_attention'}


def never_cut(rows):
    """Positions no EDF boundary may take: a split layer's pieces, and an attention with the projections
    that feed and follow it."""
    feeds, users = _edges(rows)
    spans = []
    for i, row in enumerate(rows):
        if row.get('op') != 'scaled_dot_product_attention':
            continue
        ends = [i]
        for step in (feeds, users):
            seen, todo = set(), [i]
            while todo:
                for other in step[todo.pop()]:
                    if other not in seen:
                        seen.add(other)
                        (ends if rows[other].get('op') in DENSE_OPS else todo).append(other)
        spans.append((min(ends), max(ends)))
    return inside_split_layer(rows) | _inside(spans)


def one_breath(rows):
    """Positions cut only when there is no other: a contraction through its elementwise followers into
    the next one (matmul, bias, GELU, matmul) runs in one go."""
    _, users = _edges(rows)
    spans = []
    for i, row in enumerate(rows):
        if row.get('op') not in DENSE_OPS:
            continue
        value = i
        while len(users[value]) == 1:   # a value read twice (modulation, time embedding) is not one chain
            value = users[value][0]
            if rows[value].get('op') in CONTRACTION:
                spans.append((i, value))
                break
            if rows[value].get('op') not in ELEMENTWISE:
                break
    return _inside(spans)


def cut_cost(rows, cut):
    """(splits a contraction from its activation, bytes one EDF hands to the next) for a cut before rows[cut]."""
    left = {row['name']: row for row in rows[:cut]}
    crossing, chained, sticky = set(), set(), False
    for row in rows[:cut]:
        if row.get('op') in CONTRACTION or row.get('op') in ELEMENTWISE and chained.intersection(row.get('inputs', ())):
            chained.add(row['name'])
    read = {name for row in rows[:cut] for name in row.get('inputs', ())}
    for row in rows[cut:]:
        for name in row.get('inputs', ()):
            if name in left:
                crossing.add(name)
                if name not in read:   # only its first reader is its activation; a later add is just a residual
                    sticky |= name in chained and row.get('op') in ELEMENTWISE
                    read.add(name)
    return sticky, sum(left[name].get('out_bytes', 0) for name in crossing)


def semantic_bisection(nodes, region, may_part=None):
    """Choose, at the coarsest level with a complete module boundary, the cheapest one for the execution graph.

    Cheapest: keeps a contraction with its activation, then hands over the fewest bytes, then nearest half.
    Cuts leaving under a quarter of the nodes on one side are used only when there is no other.

    Module intervals crossing a proposed cut disqualify that cut. Missing module
    provenance or an atomic leaf requires a rule/layout repair, not a per-op split.
    The existing partitioner must still prove the CPU values and dispatch ABI.
    """
    by_name = {node['name']: node for node in nodes}
    rows = [by_name[name] for name in region]
    if len(rows) < 4:
        raise ValueError('No two nontrivial semantic graph children; inspect the owning rule/layout')
    depth = max((len(row['modules']) for row in rows), default=0)
    # a layer (its pieces, its attention) stays in one EDF; may_part is the last resort's narrower set of bans
    forbidden = never_cut(rows) if may_part is None else may_part(rows)
    avoided = one_breath(rows)
    # second pass: shape-only strays do not make two modules overlap
    for soft, skip, level in ((a, s, l) for a in (avoided, set()) for s in (frozenset(), SHAPE_ONLY) for l in range(depth)):
        intervals = {}
        for index, row in enumerate(rows):
            if row.get('op') in skip or len(row['modules']) <= level or not row['modules'][level]:
                continue
            path = row['modules'][level]
            first, _ = intervals.get(path, (index, index))
            intervals[path] = (first, index)
        if len(intervals) < 2:
            continue
        candidates = {point for first, last in intervals.values() for point in (first, last+1)}
        valid = [cut for cut in candidates if 2 <= cut <= len(rows)-2 and cut not in forbidden and cut not in soft
                 and not any(first < cut <= last for first, last in intervals.values())]
        if valid:
            balanced = [point for point in valid if 4*min(point, len(rows)-point) >= len(rows)]
            cut = min(balanced or valid, key=lambda point: (*cut_cost(rows, point), abs(2*point-len(rows)), point))
            reason = dict(kind='complete_module_boundary', depth=level,
                          before=region[cut], left_last=region[cut-1],
                          counts=[cut, len(rows)-cut], boundary_bytes=cut_cost(rows, cut)[1],
                          module_intervals={path: list(span) for path, span in intervals.items()})
            return [region[:cut], region[cut:]], reason
    raise ValueError('No complete module boundary; semantic provenance/rule repair required')


def failed_region(report, manifest, *, memory_guard=False):
    """Only an actual SDK compile rejection or a guard during compile can split."""
    phase = report.get('status', '')
    for name, nodes in manifest.get('source_regions', {}).items():
        state = report.get('units', {}).get(name, {})
        rejected = state.get('status') == 'compiler_rejected'
        rejected |= (phase == 'compile:'+name+'_failed'
                     and report.get('error_type') == 'UnsupportedOpError')
        if rejected or memory_guard and phase == 'compile:'+name:
            return nodes
    raise ValueError('Preparation, replay, numerical, admission or unknown failure; do not subdivide blindly')


def replace_failed(regions, failed, children):
    if len(children) != 2 or any(not child for child in children):
        raise ValueError('Exactly two nonempty semantic children required')
    if children[0]+children[1] != failed or len(set(failed)) != len(failed):
        raise ValueError('Children must cover their failed parent exactly once in source order')
    matches = [index for index, region in enumerate(regions) if region == failed]
    if len(matches) != 1:
        raise ValueError('Failed parent must be exactly one current leaf')
    index = matches[0]
    return regions[:index]+children+regions[index+1:]


# Most EDFs each split mode starts with (failures are bisected past it); None = compile the whole graph.
COMPILE_MODES = dict(whole=None, split_lossless=15, split_saving=25)


def partition_nodes(exported):
    """(graph nodes for the partitioner, weight bytes) of a captured export."""
    from torch.export.graph_signature import InputKind
    from .memory_partition import op_name
    graph = exported.module().graph
    data = {spec.arg.name for spec in exported.graph_signature.input_specs if spec.kind == InputKind.USER_INPUT}
    for node in graph.nodes:   # what depends on user inputs; the rest is weights, sent once
        if any(a.name in data for a in node.all_input_nodes):
            data.add(node.name)
    sizes = {name: t.numel()*t.element_size() for name, t in exported.state_dict.items()}
    held = {node.name: sizes[str(node.target)] for node in graph.nodes if node.op == 'get_attr' and str(node.target) in sizes}
    held.update({spec.arg.name: sizes[spec.target] for spec in exported.graph_signature.input_specs if spec.target in sizes})
    nodes = [dict(name=node.name, op=op_name(node.target),
                  weight_bytes=sum(held.pop(a.name, 0) for a in node.all_input_nodes),   # counted at its first reader
                  inputs=[a.name for a in node.all_input_nodes],
                  out_bytes=getattr(node.meta.get('val'), 'nbytes', 0) if node.name in data else 0,
                  modules=[str(item[0]) for item in node.meta.get('nn_module_stack', {}).values()])
             for node in graph.nodes if node.op in ('call_function', 'call_method')]
    return nodes, sum(t.numel()*t.element_size() for t in exported.state_dict.values())


def predict_partition(nodes, weight_bytes, process_memory_limit, mode):
    """(regions, record) for a split mode: at most its EDF count, weights balanced. Planned, not compiled."""
    from .memory_partition import boundary_bytes, plan_units, risky
    # the build worker holds the weights, so only the rest of the limit is the compiler's
    budget = max(process_memory_limit-weight_bytes, process_memory_limit//4)
    regions = plan_units(nodes, COMPILE_MODES[mode])
    by_name = {n['name']: n for n in nodes}
    return regions, dict(mode=mode, regions=len(regions), max_units=COMPILE_MODES[mode], budget_bytes=budget,
                         weight_bytes=weight_bytes, boundary_bytes=boundary_bytes(nodes, regions),
                         predicted_over_budget=sum(bool(risky([by_name[n] for n in r], budget)) for r in regions))


def preview_modes(captured, process_memory_limit):
    """Compile-free EDF count and hand-over bytes of every mode, in the shape FuryFast's POST /api/compile takes."""
    import torch
    nodes, weight_bytes = partition_nodes(torch.export.load(Path(captured)/'stage.pt2'))
    return preview_nodes(nodes, weight_bytes, process_memory_limit)


def preview_nodes(nodes, weight_bytes, process_memory_limit):
    from .memory_partition import describe
    out = dict(whole=dict(edfs=1, boundary_bytes=0, **describe(nodes, [[n['name'] for n in nodes]], 0)))
    for mode in ('split_lossless', 'split_saving'):
        regions, report = predict_partition(nodes, weight_bytes, process_memory_limit, mode)
        out[mode] = dict(edfs=report['regions'], boundary_bytes=report['boundary_bytes'],
                         **describe(nodes, regions, report['budget_bytes']))
    return out


PART_QUESTION = ('층을 더 잘게 나눠도 한 조각이 컴파일러 메모리 한도(%.0f GiB)를 넘었습니다. 추천: 메모리 한도를 올려 다시 빌드합니다. '
                 '올릴 수 없으면 같은 층(또는 attention 묶음)을 서로 다른 EDF로 나눠 진행할 수 있고, 성능이 조금 감소합니다.')
# Last resort, narrowest first: let an attention part from its projections, then even the pieces of one layer.
PARTING = (('attention', lambda rows: inside_split_layer(rows)), ('layer_pieces', lambda rows: set()))


def part_layer(nodes, region):
    """(children, reason) that breaks the one-EDF-per-layer rule as little as possible, or None."""
    for kind, bans in PARTING:
        try:
            children, reason = semantic_bisection(nodes, region, may_part=bans)
            return children, dict(reason, parted=kind)
        except ValueError:
            pass


def layer_column_rules(captured, region, chunks=3):
    """Split-plan rules that compute the region's not-yet-split linears in ``chunks`` column pieces: less
    compiler memory, still one EDF. Three is what let grouped Q/K/V linears compile when measured."""
    import torch
    from .memory_partition import op_name
    exported = torch.export.load(Path(captured)/'stage.pt2')
    graph = exported.module().graph
    stored = {spec.arg.name: exported.state_dict[spec.target] for spec in exported.graph_signature.input_specs
              if spec.target in exported.state_dict}

    def shape(node):
        value = node.meta.get('val', stored.get(node.name))
        return list((exported.state_dict[str(node.target)] if value is None else value).shape)

    rules, wanted = {}, set(region)
    for node in graph.nodes:
        if node.name not in wanted or node.op != 'call_function' or op_name(node.target) != 'linear':
            continue
        stack = list((node.meta.get('nn_module_stack') or {}).values())
        if stack and '.split_chunk_' in str(stack[-1][0]):
            continue
        x, w = shape(node.args[0]), shape(node.args[1])
        if len(w) == 2 and w[0] % chunks == 0:
            rules[tuple(x), tuple(w)] = dict(op='linear', x_shape=x, w_shape=w, split=dict(axis='columns', chunks=chunks),
                                             why=dict(reason='unit over compiler memory'))
    return list(rules.values())


def run_adaptive(captured, output, command, *, split_budget=None, memory_limit=77_000_000_000,
                 nodes=None, runner=None, process_memory_limit=0, thread_schedule=(), initial_regions=None, unit_per_process=False, compile_mode='whole', part_layers=False):
    """Durable 1→2→3… control; successful payloads require exact replay.

    Explicit fixed-partition CLI calls remain diagnostic overrides. An explicit
    split-budget stop leaves the whole-model task pending. Existing output is never overwritten
    or silently used to reset the issue's attempt count.

    ``thread_schedule`` (opt-in) lists compiler thread counts (RAYON_NUM_THREADS) to try on
    the same partition: when an attempt is stopped by the memory guard, the next count is
    tried before the failed leaf is split. Each new partition starts again from the first.
    ``initial_regions`` (opt-in) starts from an earlier run's partition instead of the whole.
    ``unit_per_process`` (opt-in) compiles one new unit per worker process and continues in a
    fresh process with ``--reuse``, so one unit's compiler memory is not carried into the next.
    An integer N compiles up to N new units per process: for many small units, where restarting
    (loading, partitioning, replaying reused units) costs more than the compiles themselves.
    """
    from .compile_job import MEMORY_EXCEEDED, run_compiler
    if compile_mode not in COMPILE_MODES:
        raise ValueError('compile_mode must be one of '+', '.join(COMPILE_MODES))
    if compile_mode != 'whole' and process_memory_limit <= 0:
        raise ValueError('A split compile mode needs process_memory_limit to size its units')
    if split_budget is not None and (type(split_budget) is not int or split_budget < 0):
        raise ValueError('An explicit split budget must be a nonnegative integer')
    if type(unit_per_process) is not bool and (type(unit_per_process) is not int or unit_per_process < 1):
        raise ValueError('unit_per_process must be a bool or a positive integer')
    thread_schedule = tuple(thread_schedule)
    if any(type(t) is not int or t < 1 for t in thread_schedule):
        raise ValueError('Thread counts must be positive integers')
    captured, output = Path(captured), Path(output)
    contract = json.loads((captured/'contract.json').read_text())
    value = sha256()
    with (captured/'stage.pt2').open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    graph_hash = value.hexdigest()
    if graph_hash != contract['stage.pt2_sha256']:
        raise ValueError('Captured graph checksum differs')
    weight_bytes = 0
    if nodes is None:
        import torch
        nodes, weight_bytes = partition_nodes(torch.export.load(captured/'stage.pt2'))
    else:
        weight_bytes = sum(node.get('weight_bytes', 0) for node in nodes)
    names = [node['name'] for node in nodes]
    if not names or len(names) != len(set(names)):
        raise ValueError('A nonempty graph with unique source operation IDs is required')
    if initial_regions is not None:
        initial_regions = [list(region) for region in initial_regions]
        if not initial_regions or any(not r for r in initial_regions) or sum(initial_regions, []) != names:
            raise ValueError('Initial regions must cover the graph exactly once in source order')
    predicted = None
    if compile_mode != 'whole' and initial_regions is None:
        regions, predicted = predict_partition(nodes, weight_bytes, process_memory_limit, compile_mode)
        if len(regions) > 1:
            initial_regions = regions
    if compile_mode != 'whole':   # one unit per process: memory carried over from the last unit would force a needless split
        unit_per_process = unit_per_process or True
    output.mkdir(parents=True, exist_ok=False)
    regions, history, previous = initial_regions or [names], [], None
    tree = dict(id='root', node_ids=names, status='pending')
    leaves = [tree] if len(regions) == 1 else [dict(id=f'r{i}', node_ids=r, status='pending') for i, r in enumerate(regions)]
    if len(leaves) > 1:
        tree['children'] = list(leaves)   # its own list: leaves is rewritten as units are bisected
    try_index = 0
    run = runner or run_compiler

    def save(status, **extra):
        write_json(output/'history.json', dict(schema='furyno5.adaptive-partition.v1',
            graph_sha256=graph_hash, tree=tree, attempts=history, splits_used=len(regions)-1,
            split_budget=split_budget, whole_model_optimization_complete=False,
            memory_prediction=predicted))
        from .fragmentation_review import review_fragmentation
        if compile_mode != 'whole':
            extra = dict(extra, edf_limit=COMPILE_MODES[compile_mode], over_edf_limit=len(regions) > COMPILE_MODES[compile_mode])
        write_json(output/'result.json', dict(status=status, region_count=len(regions),
            partition_policy='whole_then_bisect_failed_leaf', graph_sha256=graph_hash,
            fragmentation_review=review_fragmentation(compiler_units=len(regions), runtime_calls=None),
            npu_execution='not_run', optimization_complete=False, **extra))

    # Every split increases the leaf count; no per-op fallback means this is finite.
    for attempt in range((len(nodes) if split_budget is None else split_budget)+1+len(nodes)*(len(thread_schedule)+unit_per_process)):
        folder = output/f'attempt-{attempt+1}'
        folder.mkdir()
        bundle = folder/'bundle'
        args = [*command, '--captured', str(captured), '--output', str(bundle), '--parts', str(len(regions))]
        if len(regions) > 1:
            write_json(folder/'regions.json', regions)
            args += ['--regions', str(folder/'regions.json')]
        if previous is not None:
            args += ['--reuse', str(previous)]
        if unit_per_process:
            args += ['--stop-after-fresh', str(int(unit_per_process))]
        env = dict(os.environ)
        if thread_schedule:
            env['RAYON_NUM_THREADS'] = str(thread_schedule[try_index])
        record = dict(attempt=attempt+1, regions=len(regions), argv=args, status='running',
                      threads=env.get('RAYON_NUM_THREADS'))
        history.append(record)
        save('compiling', current_attempt=attempt+1)
        try:
            with (folder/'worker.log').open('xb') as log:
                code = run(args, log=log, env=env, timeout=None, memory_limit=0,
                           split_seconds=0, cgroup_memory_limit=memory_limit,
                           tree_memory_limit=process_memory_limit)
        except (OSError, ValueError, RuntimeError) as error:
            record.update(status='worker_control_failed', error=str(error))
            save('worker_control_failed', reason=str(error))
            return 1
        report = json.loads((bundle/'result.json').read_text()) if (bundle/'result.json').is_file() else {}
        path = bundle/('stage.json' if (bundle/'stage.json').is_file() else 'stage.partial.json')
        manifest = json.loads(path.read_text()) if path.is_file() else {}
        memory_guard = MEMORY_EXCEEDED in _tail(folder/'worker.log')
        record.update(returncode=code, status=report.get('status', 'worker_failed'),
                      report=str(bundle/'result.json'), memory_guard=memory_guard)
        for name, row in report.get('units', {}).items():
            if row.get('status') != 'compiled_not_executed':
                continue
            source = manifest.get('source_regions', {}).get(name)
            for leaf in leaves:
                if leaf['node_ids'] == source:
                    leaf.update(status='compiled_not_executed', evidence=record['report'])
        if code == 0 and (bundle/'stage.json').is_file():
            if any(leaf['status'] != 'compiled_not_executed' for leaf in leaves):
                save('incomplete_compilation_evidence')
                return 1
            save('compiled_not_executed', final_bundle=str(bundle))
            return 0
        if unit_per_process and code == 3 and report.get('status') == 'paused_after_fresh_units':
            previous = bundle  # same partition and thread count, next unit in a new process
            save('continuing_in_new_process')
            continue
        if report.get('status') == 'partial_compilation_failed' and not memory_guard:
            # keep-going attempt: every rejected region is handled, independent ones were compiled in this attempt.
            rejected = [(manifest['source_regions'][name], report['units'][name])
                        for name in manifest.get('source_regions', {})
                        if report.get('units', {}).get(name, {}).get('status') == 'compiler_rejected']
            if not rejected:
                save('repair_required', reason='partial report without rejected regions', failed_report=record['report'])
                return 1
            progressed, ask = False, []
            for failed, row in rejected:
                leaf = next(leaf for leaf in leaves if leaf['node_ids'] == failed)
                try:
                    children, reason = semantic_bisection(nodes, failed)
                except ValueError as error:
                    out_of_memory = 'memory explosion' in str(row.get('error') or report.get('error'))
                    parted = part_layer(nodes, failed) if out_of_memory else None
                    if not (parted and part_layers):
                        leaf.update(status='unrepaired', boundary_evidence=str(error), evidence=record['report'],
                                    stop_reason='layer_over_memory' if parted else 'no_valid_semantic_graph_split')
                        ask += failed if parted else []
                        continue
                    children, reason = parted
                if split_budget is not None and len(regions)-len(initial_regions or [names]) >= split_budget:
                    save('repair_budget_exhausted', unrepaired=[l['id'] for l in leaves if l.get('status') == 'unrepaired'])
                    return 1
                index = leaves.index(leaf)
                leaf.update(status='compiler_rejected', evidence=record['report'], split_reason=reason,
                            children=[dict(id=leaf['id']+str(i), node_ids=child, status='pending')
                                      for i, child in enumerate(children)])
                regions = replace_failed(regions, failed, children)
                leaves[index:index+1] = leaf['children']
                progressed = True
            if not progressed:
                # Nothing left to split: keep the independent successes in the bundle, report the rest.
                unrepaired = [l['id'] for l in leaves if l.get('status') == 'unrepaired']
                if ask:   # asked last, so the other rejected regions have been split as far as they go
                    save('user_choice_required', question=PART_QUESTION % (process_memory_limit/2**30),
                         failed_nodes=ask, unrepaired=unrepaired)
                else:
                    save('partial_repair_required', unrepaired=unrepaired)
                return 1
            try_index = 0
            previous = bundle
            save('repartitioning_failed_leaves', unrepaired=[l['id'] for l in leaves if l.get('status') == 'unrepaired'])
            continue
        try:
            failed = failed_region(report, manifest, memory_guard=memory_guard)
        except ValueError as error:
            save('repair_required', reason=str(error), failed_report=record['report'])
            return 1
        if memory_guard and try_index+1 < len(thread_schedule):
            try_index += 1  # same partition, fewer compiler threads
            previous = bundle
            save('retrying_with_fewer_threads', next_threads=thread_schedule[try_index])
            continue
        leaf = next(leaf for leaf in leaves if leaf['node_ids'] == failed)
        leaf.update(status='compiler_rejected', evidence=record['report'], memory_guard=memory_guard)
        if split_budget is not None and len(regions)-len(initial_regions or [names]) >= split_budget:
            leaf['next_action'] = 'Existing repair budget exhausted; preserve evidence and request review'
            save('repair_budget_exhausted', next_action=leaf['next_action'])
            return 1
        children, problem = None, None
        try:
            children, reason = semantic_bisection(nodes, failed)
        except ValueError as error:
            problem = str(error)
            out_of_memory = memory_guard or 'memory explosion' in json.dumps(report)
            parted = part_layer(nodes, failed) if out_of_memory else None
            if parted and not part_layers:
                leaf.update(stop_reason='layer_over_memory')
                save('user_choice_required', question=PART_QUESTION % (process_memory_limit/2**30), failed_nodes=failed)
                return 1
            if parted:
                children, reason = parted
        if children is None:
            leaf.update(stop_reason='no_valid_semantic_graph_split', boundary_evidence=problem,
                        next_action='Inspect rule/layout/tensor-tiling repair; model acceptance pending')
            save('semantic_boundary_repair_required', reason=problem)
            return 1
        index = leaves.index(leaf)
        leaf.update(split_reason=reason, children=[dict(id=leaf['id']+str(i), node_ids=child, status='pending')
                                                 for i, child in enumerate(children)])
        regions = replace_failed(regions, failed, children)
        try_index = 0
        leaves[index:index+1] = leaf['children']
        previous = bundle
        save('repartitioning_failed_leaf')
    raise AssertionError('Unreachable bounded adaptive loop')
