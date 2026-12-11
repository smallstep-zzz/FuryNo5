"""Semantic Pattern Registry and Semantic IR.

FuryNo5 receives ATen graphs in which one original function is often split into
several small operations. This module recovers the original meaning:

1. ``REGISTRY`` holds one ``Pattern`` per semantic operation (id, name, stage,
   matcher, semantic op, lowering candidates, validation tolerance).
2. ``recognize`` walks a captured graph and returns a ``SemanticIR``: a
   non-destructive annotation of which ATen nodes form which semantic op.
   Larger block patterns claim nodes first so matches never overlap.
3. ``plan`` lists, for every recognized op, the lowering candidates that apply
   and why the others do not. Recognition never forces one fused kernel.

Matchers check connectivity, single use, shape, dtype, axes and broadcasting,
not only operation names. Patterns live in ``semantic_patterns.py``.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional

STAGES = {1: 'common operation recovery', 2: 'model structure recovery', 3: 'special structures and memory'}
LOWERING_KINDS = ('official_kernel', 'preserve_aten', 'graph_rewrite', 'furyno5_tcl', 'decompose', 'pending')


@dataclass(frozen=True)
class Lowering:
    """One way to implement a semantic op on RNGD.

    ``check(match)`` returns None when this candidate applies to the match, or a
    reason string when it does not (dtype, shape, missing kernel, ...).
    """
    kind: str
    target: str
    note: str = ''
    check: Optional[Callable] = None

    def __post_init__(self):
        if self.kind not in LOWERING_KINDS:
            raise ValueError(f'unknown lowering kind {self.kind}')


@dataclass(frozen=True)
class Pattern:
    id: str
    name: str
    stage: int
    category: str
    semantic_op: str
    match: Callable
    lowerings: tuple = ()
    tolerance: dict = field(default_factory=dict)  # dtype -> (atol, rtol) for the validation gate
    stateful: bool = False
    priority: int = 50  # larger claims nodes first (blocks before their parts)


@dataclass
class Match:
    """What a matcher found: the ATen nodes it covers and the operands by role."""
    nodes: list
    inputs: dict
    output: object
    attrs: dict = field(default_factory=dict)


@dataclass
class SemanticNode:
    pattern: Pattern
    match: Match

    def as_dict(self, candidates=None):
        value = {'pattern': self.pattern.id, 'name': self.pattern.name, 'semantic_op': self.pattern.semantic_op,
                 'stage': self.pattern.stage, 'category': self.pattern.category, 'stateful': self.pattern.stateful,
                 'aten_nodes': [n.name for n in self.match.nodes], 'output': getattr(self.match.output, 'name', None),
                 'inputs': {role: getattr(n, 'name', repr(n)) for role, n in self.match.inputs.items()},
                 'attrs': _jsonable(self.match.attrs)}
        if candidates is not None:
            value['candidates'] = candidates
        return value


@dataclass
class SemanticIR:
    nodes: list
    graph_ops: int
    covered_ops: int

    def by_pattern(self):
        counts = {}
        for node in self.nodes:
            counts[node.pattern.id] = counts.get(node.pattern.id, 0) + 1
        return dict(sorted(counts.items()))

    def report(self, with_plan=True):
        planned = plan(self) if with_plan else [None] * len(self.nodes)
        return {'schema': 'furyno5.semantic-ir.v1', 'graph_ops': self.graph_ops, 'covered_ops': self.covered_ops,
                'patterns': self.by_pattern(),
                'nodes': [n.as_dict(c) for n, c in zip(self.nodes, planned)]}


REGISTRY = {}


def register(pattern):
    if pattern.id in REGISTRY:
        raise ValueError(f'duplicate semantic pattern {pattern.id}')
    if pattern.stage not in STAGES:
        raise ValueError(f'unknown stage {pattern.stage}')
    REGISTRY[pattern.id] = pattern
    return pattern


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return getattr(value, 'name', str(value))


def _graph(source, example_inputs=None):
    import torch
    if isinstance(source, torch.export.ExportedProgram):
        return source.graph
    if isinstance(source, torch.fx.GraphModule) and example_inputs is None:
        return source.graph
    with torch.no_grad():
        return torch.export.export(source.eval(), tuple(example_inputs), strict=False).graph


def recognize(source, example_inputs=None, patterns=None):
    """Annotate a graph (ExportedProgram, GraphModule or module + inputs); the graph is unchanged."""
    from . import semantic_patterns  # noqa: F401  registers the built-in patterns
    graph = _graph(source, example_inputs)
    chosen = [REGISTRY[p] for p in patterns] if patterns else list(REGISTRY.values())
    chosen.sort(key=lambda p: -p.priority)
    calls = [n for n in graph.nodes if n.op == 'call_function']
    claimed, found = set(), []
    for pattern in chosen:
        for node in calls:
            if node in claimed:
                continue
            try:
                match = pattern.match(node)
            except (KeyError, IndexError, TypeError, AttributeError, ValueError):
                match = None  # a malformed neighbourhood is simply not this pattern
            if match is None or any(n in claimed for n in match.nodes):
                continue
            claimed.update(match.nodes)
            found.append(SemanticNode(pattern, match))
    order = {n: i for i, n in enumerate(graph.nodes)}
    found.sort(key=lambda s: order.get(s.match.output, 0))
    return SemanticIR(found, len(calls), len(claimed))


def plan(ir):
    """For every semantic node: each lowering candidate, whether it applies, and why not."""
    result = []
    for node in ir.nodes:
        options = []
        for lowering in node.pattern.lowerings:
            reason = lowering.check(node.match) if lowering.check else None
            options.append({'kind': lowering.kind, 'target': lowering.target, 'applies': reason is None,
                            **({'reason': reason} if reason else {}), **({'note': lowering.note} if lowering.note else {})})
        result.append(options)
    return result


def selections(ir, kinds=('official_kernel', 'preserve_aten', 'graph_rewrite')):
    """Collect the first applicable candidate per node for the routes that can apply it now.

    Returns ``{'official_kernels': [...], 'preserve_ops': [...], 'rewrites': [...]}`` for
    ``route_official_kernels``, ``inference_decompositions`` and ``semantic_rewrites.run``.
    """
    families, preserve, rewrites = [], [], []
    for options in plan(ir):
        # Graph rewrites change the graph before the other routes, so every applicable one is taken.
        for option in options:
            if option['applies'] and option['kind'] == 'graph_rewrite' and 'graph_rewrite' in kinds and option['target'] not in rewrites:
                rewrites.append(option['target'])
        first = next((o for o in options if o['applies'] and o['kind'] in kinds and o['kind'] != 'graph_rewrite'), None)
        if first is not None:
            bucket = families if first['kind'] == 'official_kernel' else preserve
            if first['target'] not in bucket:
                bucket.append(first['target'])
    return {'official_kernels': families, 'preserve_ops': preserve, 'rewrites': rewrites}
