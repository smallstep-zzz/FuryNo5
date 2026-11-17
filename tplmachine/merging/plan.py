"""Work-directory layout and step partition rules shared by the merge tools.

A work directory holds ``plan.json`` (the package execution plan) and ``sources.json``
(kernel id -> TCL source). Steps whose inputs are all parameters/buffers or other
folded tensors are folded at load time by fxbX; the remaining "live" steps are merged.
"""
import json
from pathlib import Path


def load(root):
    root = Path(root)
    return json.loads((root / 'plan.json').read_text()), json.loads((root / 'sources.json').read_text())


def live_steps(plan, entry='forward'):
    """Steps fxbX does not fold at load, in plan order (same rule as fxbX)."""
    tensors = plan['tensors']
    const = {n for n, s in tensors.items() if s['kind'] in ('parameter', 'buffer')}
    live = []
    for step in plan['entries'][entry]['steps']:
        if all(i in const for i in step['inputs']):
            const.update(step['outputs'])
        else:
            live.append(step)
    return live


def boundary(plan, live, start, end, entry='forward'):
    """External inputs (first-use order) and consumed outputs of live steps [start, end)."""
    group = live[start:end]
    later = set(plan['entries'][entry]['outputs']) | {i for s in live[end:] for i in s['inputs']}
    produced, inputs = set(), []
    for step in group:
        for name in step['inputs']:
            if name not in produced and name not in inputs:
                inputs.append(name)
        produced.update(step['outputs'])
    outputs = [o for step in group for o in step['outputs'] if o in later]
    return group, inputs, outputs
