"""Deterministic legality checker. No learned model can override its decisions.

This checks the declared abstract model, not undocumented silicon behavior.
Every buffer access is whole-buffer and every operation is an atomic DAG node.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import heapq
from .ir import Program, Profile
from .io import InputError


@dataclass(frozen=True)
class Issue:
    code: str
    subject: str
    message: str


@dataclass
class Validation:
    issues: list[Issue]
    dependencies: list[set[int]]
    order: list[int]
    ancestors: list[set[int]]

    @property
    def valid(self):
        return not self.issues

    def to_dict(self):
        return {"schema": "tplmachine.validation.v1", "structurally_valid": self.valid,
                "numerical_correctness": "not_checked", "hardware_safety": "not_certified",
                "issues": [asdict(x) for x in self.issues],
                "scope": "declared IR and profile only; conservative whole-buffer alias analysis"}

    def require(self):
        if not self.valid:
            raise InputError("; ".join(f"{x.code}({x.subject}): {x.message}" for x in self.issues[:12]))
        return self


def validate(program: Program, profile: Profile) -> Validation:
    ops = program.operations
    by_op = {o.id: i for i, o in enumerate(ops)}
    buffers = {b.id: b for b in program.buffers}
    result = Validation([], [set() for _ in ops], [], [set() for _ in ops])
    def issue(code, subject, message):
        result.issues.append(Issue(code, subject, message))
    if program.target != profile.target:
        issue("TARGET", program.name, "program target and profile target differ")
    previous = {}
    uses = {b: set() for b in buffers}
    writers = {b: set() for b in buffers}
    readers = {b: set() for b in buffers}
    for i, op in enumerate(ops):
        if op.context not in profile.contexts:
            issue("CONTEXT", op.id, f"unknown context {op.context}")
        for dep in op.deps:
            if dep not in by_op:
                issue("DEPENDENCY", op.id, f"unknown dependency {dep}")
            else:
                result.dependencies[i].add(by_op[dep])
        if program.context_order and op.context in previous:
            result.dependencies[i].add(previous[op.context])
        previous[op.context] = i
        cost = profile.costs.get(op.cost_key)
        if cost is None:
            issue("UNKNOWN_COST", op.id, f"no cost for {op.cost_key}; never assume zero")
        elif op.kind not in cost.kinds:
            issue("OP_KIND", op.id, f"cost {op.cost_key} does not cover {op.kind}")
        for bid in set(op.reads) | set(op.writes):
            if bid not in buffers:
                issue("BUFFER", op.id, f"unknown buffer {bid}")
                continue
            uses[bid].add(i)
            if cost is not None and buffers[bid].region not in cost.accessible_regions:
                issue("LOCALITY", op.id, f"{bid} is not accessible from this operation's placement")
        for bid in op.reads:
            if bid in buffers:
                readers[bid].add(i)
        for bid in op.writes:
            if bid in buffers:
                writers[bid].add(i)
    # Mechanical shape/arity checks for the explicit built-in semantic subset.
    # Custom operations remain structurally checkable but numerically unproved.
    for op in ops:
        if any(bid not in buffers for bid in op.reads + op.writes):
            continue
        ins = [buffers[x] for x in op.reads]
        outs = [buffers[x] for x in op.writes]
        if op.kind in ("copy", "relu", "add", "mul", "matmul", "reduce_sum"):
            expected_inputs = 2 if op.kind in ("add", "mul", "matmul") else 1
            if len(ins) != expected_inputs or len(outs) != 1:
                issue("ARITY", op.id, "built-in operation input/output count mismatch")
                continue
            if any(x.dtype != outs[0].dtype for x in ins):
                issue("DTYPE", op.id, "implicit casts are not part of the built-in semantic subset")
            if op.kind == "matmul":
                valid = (len(ins[0].shape) == len(ins[1].shape) == 2
                         and ins[0].shape[1] == ins[1].shape[0]
                         and outs[0].shape == (ins[0].shape[0], ins[1].shape[1]))
            elif op.kind == "reduce_sum":
                valid = outs[0].shape == ()
            else:
                valid = all(x.shape == outs[0].shape for x in ins)
            if not valid:
                issue("SHAPE", op.id, "built-in shape rule violated; broadcasting is not implicit")
    indegree = [len(x) for x in result.dependencies]
    successors = [set() for _ in ops]
    for i, deps in enumerate(result.dependencies):
        for dep in deps:
            successors[dep].add(i)
    ready = [i for i, n in enumerate(indegree) if n == 0]
    heapq.heapify(ready)
    while ready:
        i = heapq.heappop(ready)
        result.order.append(i)
        for dep in result.dependencies[i]:
            result.ancestors[i].update(result.ancestors[dep])
            result.ancestors[i].add(dep)
        for nxt in sorted(successors[i]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(result.order) != len(ops):
        issue("CYCLE", program.name, "data/context dependencies contain a cycle")
        return result
    def before(a, b):
        return a in result.ancestors[b]
    for b in program.buffers:
        region = profile.memories.get(b.region)
        if region is None:
            issue("REGION", b.id, f"unknown memory region {b.region}")
        else:
            if b.offset % region.alignment:
                issue("ALIGNMENT", b.id, f"offset must be aligned to {region.alignment}")
            if b.offset + b.allocation_bytes > region.capacity_bytes:
                issue("CAPACITY", b.id, f"allocation exceeds LOCAL capacity in {b.region}")
        if not uses[b.id]:
            issue("UNUSED", b.id, "unreferenced allocation; remove it or model its accesses")
        for reader in readers[b.id]:
            if not b.initialized and not any(before(w, reader) for w in writers[b.id]):
                issue("UNINITIALIZED", ops[reader].id, f"{b.id} has no preceding producer")
        if b.output and not b.initialized and not writers[b.id]:
            issue("OUTPUT", b.id, "output is never produced")
        for writer in writers[b.id]:
            for other in uses[b.id]:
                if writer != other and not before(writer, other) and not before(other, writer):
                    issue("UNORDERED_HAZARD", b.id, f"{ops[writer].id} and {ops[other].id} need explicit ordering")
    def dead_before(a, b):
        # Input B exists from time zero; output A stays live through graph completion.
        return (not a.output and not b.initialized and bool(uses[a.id]) and bool(uses[b.id])
                and all(before(x, y) for x in uses[a.id] for y in uses[b.id]))
    for i, a in enumerate(program.buffers):
        for b in program.buffers[i + 1:]:
            if a.region != b.region:
                continue
            overlap = max(a.offset, b.offset) < min(a.offset + a.allocation_bytes, b.offset + b.allocation_bytes)
            if overlap and not dead_before(a, b) and not dead_before(b, a):
                issue("LIVE_ALIAS", f"{a.id}/{b.id}", "overlapping address ranges are not proven disjoint in lifetime")
    return result
