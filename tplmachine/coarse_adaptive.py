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


def semantic_bisection(nodes, region):
    """Choose the coarsest complete module boundary nearest half the node count.

    Module intervals crossing a proposed cut disqualify that cut. Missing module
    provenance or an atomic leaf requires a rule/layout repair, not a per-op split.
    The existing partitioner must still prove the CPU values and dispatch ABI.
    """
    by_name = {node['name']: node for node in nodes}
    rows = [by_name[name] for name in region]
    if len(rows) < 4:
        raise ValueError('No two nontrivial semantic graph children; inspect the owning rule/layout')
    depth = max((len(row['modules']) for row in rows), default=0)
    for level in range(depth):
        intervals = {}
        for index, row in enumerate(rows):
            if len(row['modules']) <= level or not row['modules'][level]:
                continue
            path = row['modules'][level]
            first, _ = intervals.get(path, (index, index))
            intervals[path] = (first, index)
        if len(intervals) < 2:
            continue
        candidates = {point for first, last in intervals.values() for point in (first, last+1)}
        valid = [cut for cut in candidates if 2 <= cut <= len(rows)-2
                 and not any(first < cut <= last for first, last in intervals.values())]
        if valid:
            cut = min(valid, key=lambda point: (abs(2*point-len(rows)), point))
            reason = dict(kind='complete_module_boundary', depth=level,
                          before=region[cut], left_last=region[cut-1],
                          counts=[cut, len(rows)-cut],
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


def run_adaptive(captured, output, command, *, split_budget=None, memory_limit=77_000_000_000,
                 nodes=None, runner=None, process_memory_limit=0, thread_schedule=(), initial_regions=None, unit_per_process=False):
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
    if nodes is None:
        import torch
        exported = torch.export.load(captured/'stage.pt2')
        nodes = [dict(name=node.name,
                      modules=[str(item[0]) for item in node.meta.get('nn_module_stack', {}).values()])
                 for node in exported.module().graph.nodes if node.op in ('call_function', 'call_method')]
        del exported
    names = [node['name'] for node in nodes]
    if not names or len(names) != len(set(names)):
        raise ValueError('A nonempty graph with unique source operation IDs is required')
    if initial_regions is not None:
        initial_regions = [list(region) for region in initial_regions]
        if not initial_regions or any(not r for r in initial_regions) or sum(initial_regions, []) != names:
            raise ValueError('Initial regions must cover the graph exactly once in source order')
    output.mkdir(parents=True, exist_ok=False)
    regions, history, previous = initial_regions or [names], [], None
    tree = dict(id='root', node_ids=names, status='pending')
    leaves = [tree] if len(regions) == 1 else [dict(id=f'r{i}', node_ids=r, status='pending') for i, r in enumerate(regions)]
    if len(leaves) > 1:
        tree['children'] = leaves
    try_index = 0
    run = runner or run_compiler

    def save(status, **extra):
        write_json(output/'history.json', dict(schema='furyno5.adaptive-partition.v1',
            graph_sha256=graph_hash, tree=tree, attempts=history, splits_used=len(regions)-1,
            split_budget=split_budget, whole_model_optimization_complete=False))
        from .fragmentation_review import review_fragmentation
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
        try:
            children, reason = semantic_bisection(nodes, failed)
        except ValueError as error:
            leaf.update(stop_reason='no_valid_semantic_graph_split', boundary_evidence=str(error),
                        next_action='Inspect rule/layout/tensor-tiling repair; model acceptance pending')
            save('semantic_boundary_repair_required', reason=str(error))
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
