"""Select replaceable kernels using official NPU task durations."""

from collections import defaultdict
from math import isfinite


def rank_hotspots(plan, events, *, entry='forward', eligible=None, limit=8):
    """Rank kernels from one profiled invocation of a validated FXBX entry.

    Sum Chrome trace durations (microseconds) across all tasks and uses of
    each kernel. Overlapping tasks contribute independently, so this ranks
    device work and does not predict end-to-end latency. Only kernels with
    complete timing coverage for their uses in the entry are returned.
    Missing timing evidence leaves no estimate for the affected kernel.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError('hotspot limit must be a positive integer')
    if isinstance(events, dict):
        events = events.get('traceEvents')
    if not isinstance(events, (list, tuple)):
        return []
    entries = plan['entries']
    if entry not in entries:
        raise ValueError(f'unknown execution plan entry: {entry}')
    if any(recipe['state_updates'] for recipe in entries.values()):
        return []

    steps = entries[entry]['steps']
    kernels = plan['kernels']
    tensors = plan['tensors']
    eligible = set(kernels if eligible is None else eligible)
    uses = defaultdict(list)
    for index, step in enumerate(steps):
        key = step['kernel']
        if key not in eligible or not step['inputs'] or len(step['outputs']) != 1:
            continue
        kernel = kernels[key]
        if (kernel.get('execution_kind', 'npu_compute') != 'npu_compute'
                or any(tensors[name]['kind'] == 'state' for name in step['inputs'])):
            continue
        uses[key].append(index)
    if not uses:
        return []

    task_prefix = f'execution_plan::{entry}::'
    index_width = len(str(len(steps)))
    durations = defaultdict(float)
    counts = defaultdict(int)
    unusable = set()
    for event in events:
        if not isinstance(event, dict):
            continue
        name = event.get('name')
        if not isinstance(name, str):
            continue
        if 'run_by_cpu' in name:
            return []
        _, marker, scope = name.partition('::Task::')
        if not marker or not scope.startswith(task_prefix):
            continue
        index_text, separator, key = scope[len(task_prefix):].partition('::')
        if (not separator or not index_text.isascii() or not index_text.isdecimal()
                or len(index_text) > index_width):
            return []
        index = int(index_text)
        if index >= len(steps) or steps[index]['kernel'] != key:
            return []
        if key not in uses:
            continue
        duration = event.get('dur')
        if (event.get('ph') != 'X' or type(duration) not in (int, float)
                or not 0 < duration < 2**53):
            unusable.add(index)
            continue
        durations[index] += duration
        counts[index] += 1

    ranked = []
    for key, indices in uses.items():
        if any(index in unusable or index not in durations for index in indices):
            continue
        total = sum(durations[index] for index in indices)
        if not isfinite(total):
            continue
        ranked.append({
            'kernel': key,
            'calls': len(indices),
            'task_events': sum(counts[index] for index in indices),
            'task_us': total,
            'mean_task_us': total / len(indices),
            'representative_step': max(indices, key=durations.__getitem__),
        })
    return sorted(ranked, key=lambda row: (-row['task_us'], row['kernel']))[:limit]
