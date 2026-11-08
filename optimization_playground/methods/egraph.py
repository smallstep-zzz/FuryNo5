"""Bounded, opt-in e-graph experiment for one stateless BF16 gated MLP.

Equivalence describes logical row-wise computation with fixed rounding boundaries,
not bitwise equivalence of independently compiled device programs. Every extracted
implementation still needs the independent oracle and official runtime evidence.
"""
from dataclasses import asdict
from itertools import product
import time

from tplmachine.io import InputError, digest
from tplmachine.research.rules import SchedulePlan
from tplmachine.research.features import extract


class EGraph:
    def __init__(self, max_nodes=64):
        self.parent, self.nodes, self.memo = [], [], {}
        self.max_nodes = max_nodes

    def find(self, index):
        while self.parent[index] != index:
            self.parent[index] = self.parent[self.parent[index]]
            index = self.parent[index]
        return index

    def add(self, operator, children=(), attributes=()):
        node = (operator, tuple(self.find(c) for c in children), tuple(attributes))
        if node in self.memo:
            return self.find(self.memo[node])
        if len(self.nodes) >= self.max_nodes:
            raise InputError('e-graph node budget exceeded')
        index = len(self.nodes)
        self.nodes.append(node); self.parent.append(index); self.memo[node] = index
        return index

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a == b:
            return False
        self.parent[max(a, b)] = min(a, b)
        return True

    def rebuild(self):
        changed = True
        while changed:
            changed, memo = False, {}
            for index, (op, children, attrs) in enumerate(self.nodes):
                node = (op, tuple(self.find(c) for c in children), attrs)
                self.nodes[index] = node
                if node in memo:
                    changed = self.union(index, memo[node]) or changed
                else:
                    memo[node] = index
            self.memo = memo


def propose(contract, *, limit=8, max_nodes=64, max_iterations=4, budget_ms=20):
    """Extract finite alternatives; preserve the unchanged baseline at index zero."""
    start = time.monotonic_ns()
    from tplmachine.research.l2_rules import supports
    ok, why = supports(contract)
    if not ok or contract['family'] != 'gated_mlp':
        raise InputError(why or 'e-graph supports gated MLP only')
    a = contract['attributes']; m, k, n = a['rows'], a['hidden'], a['intermediate']
    shapes = [[m, k], [n, k], [n, k], [k, n]]
    if (contract.get('mutation') != 'none' or len(contract['inputs']) != 4
            or any(a.get(key) for key in ('bias', 'gate_bias', 'up_bias', 'down_bias'))
            or contract.get('outputs') != [{'shape': [m, k], 'dtype': 'bfloat16'}]
            or not 1 <= m <= 32 or k*n > 1048576
            or type(limit) is not int or not 1 <= limit <= 8
            or type(max_iterations) is not int or not 1 <= max_iterations <= 4
            or not 16 <= max_nodes <= 64 or not 0 < budget_ms <= 100):
        raise InputError('bounded stateless small-MLP contract/budgets required')
    for spec, shape in zip(contract['inputs'], shapes):
        if (spec['shape'] != shape or spec['dtype'] != 'bfloat16'
                or spec['stride'] != [shape[1], 1] or spec.get('storage_offset', 0) != 0):
            raise InputError('contiguous BF16 MLP operands required')
    graph = EGraph(max_nodes)
    x = graph.add('inputs', attributes=(digest(contract),))
    pair = graph.add('separate_projections_bf16', (x,))
    gate = graph.add('gate', (pair,)); up = graph.add('up', (pair,))
    silu = graph.add('silu_fp32_then_bf16', (gate,))
    activation = graph.add('mul_then_bf16', (silu, up))
    down = graph.add('dense_output_bf16', (activation,))
    boundary = graph.add('inline')
    root = graph.add('mlp', (down, boundary))
    applied, saturated, stopped = [], False, None
    for iteration in range(max_iterations):
        if time.monotonic_ns()-start > budget_ms*1e6:
            stopped = 'time_budget'; break
        changed = False
        rules = [('pack_projections', pair, 'packed_projections_split_bf16', (x,), ()),
                 ('partition_region', boundary, 'three_stage_boundary', (), ())]
        rules += [('split_output_rows', down, 'concat_row_projections_bf16', (activation,), (parts,))
                  for parts in (2, 4) if k >= parts]
        for name, before, op, children, attrs in rules:
            try:
                after = graph.add(op, children, attrs)
            except InputError:
                stopped = 'node_budget'; break
            if graph.union(before, after):
                changed = True; applied.append({'rule': name, 'attributes': list(attrs)})
        graph.rebuild()
        if stopped: break
        if not changed:
            saturated = True; break
    if not saturated and stopped is None:
        stopped = 'iteration_budget'
    def alternatives(index):
        return [node for i, node in enumerate(graph.nodes) if graph.find(i) == graph.find(index)]
    plans = {}
    for p, d, b in product(alternatives(pair), alternatives(down), alternatives(boundary)):
        parts = d[2][0] if d[0] == 'concat_row_projections_bf16' else 1
        # Existing split-output adapter already has explicit stages. A second
        # partition annotation would be the same execution plan, so deduplicate.
        plan = SchedulePlan(pack_gate=p[0] == 'packed_projections_split_bf16', split=parts,
                            partitioned=parts == 1 and b[0] == 'three_stage_boundary')
        plans[digest(asdict(plan))] = plan
    baseline = SchedulePlan()
    def rank(plan):
        f = extract(contract, plan)
        return (f['graph_submission_count'], f['source_op_count'], f['concat_bytes'], digest(asdict(plan)))
    candidates = [baseline] + sorted([p for p in plans.values() if p != baseline], key=rank)
    selected = candidates[:limit]
    return selected, {'version': 'bounded-mlp-egraph-v1', 'elapsed_ns': time.monotonic_ns()-start,
        'e_nodes': len(graph.nodes), 'e_classes': len({graph.find(i) for i in range(len(graph.nodes))}),
        'root_class': graph.find(root), 'saturated': saturated, 'stop_reason': stopped,
        'rules': applied, 'candidate_count': len(candidates), 'selected_count': len(selected),
        'extraction_cost': 'structural submission/op/concat heuristic; not device latency',
        'numeric_equivalence': 'fixed logical rounding boundaries; device tolerance validation required',
        'plans': [asdict(p) for p in selected], 'runtime_promotion': False}


def fit(rows, **kwargs): return {'trained': False}


def rank(rows, model, budget):
    plans, _ = propose(rows[0]['contract'], limit=8)
    available = {r['candidate'] for r in rows}
    return [digest(asdict(p)) for p in plans if digest(asdict(p)) in available][:budget]
