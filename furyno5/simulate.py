"""Deterministic resource-capacity event simulation, not instruction execution.

Whole-operation context/resource reservations and optional whole-buffer bank
reservations are conservative approximations, NOT a cycle-accurate RNGD model.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import heapq
import math
from .ir import Program, Profile
from .validate import validate, Validation
from .io import InputError


@dataclass(frozen=True)
class Task:
    id: str
    duration: float
    deps: tuple[int, ...]
    demands: dict[str, int]
    relative_error: float


@dataclass(frozen=True)
class Event:
    index: int
    start: float
    end: float


def banks_touched(offset: int, size: int, banks: int, width: int) -> tuple[int, ...]:
    """Simple interleaved-address model. Real bank functions require calibration."""
    first, last = offset // width, (offset + size - 1) // width
    if last - first + 1 >= banks:
        return tuple(range(banks))
    return tuple(sorted({i % banks for i in range(first, last + 1)}))


def prepare(program: Program, profile: Profile, checked: Validation | None = None):
    checked = (checked or validate(program, profile)).require()
    capacities = dict(profile.resources)
    capacities.update({"context:" + ctx: 1 for ctx in profile.contexts})
    for key, region in profile.memories.items():
        if region.model_bank_contention:
            capacities.update({f"bank:{key}:{bank}": region.bank_ports for bank in range(region.banks)})
    buffers = {b.id: b for b in program.buffers}
    tasks = []
    for i, op in enumerate(program.operations):
        cost = profile.costs[op.cost_key]
        # Within-op work and transfer are additive. To model overlap, use separate
        # nodes with separate resources and real dependencies (not a magic max()).
        duration = cost.startup + op.work / cost.work_per_tick + op.transfer_bytes / cost.bytes_per_tick
        if not math.isfinite(duration) or duration <= 0:
            raise InputError(f"invalid computed duration: {op.id}")
        demands = dict(cost.resources)
        demands["context:" + op.context] = 1
        for bid in set(op.reads) | set(op.writes):
            b = buffers[bid]
            region = profile.memories[b.region]
            if region.model_bank_contention:
                for bank in banks_touched(b.offset, b.allocation_bytes, region.banks, region.bank_width):
                    demands[f"bank:{b.region}:{bank}"] = 1
        tasks.append(Task(op.id, duration, tuple(sorted(checked.dependencies[i])), demands, cost.relative_error))
    return tasks, capacities


def critical_weights(tasks: list[Task]) -> list[float]:
    """Reverse DAG dynamic programming. Supports dependencies not in source order."""
    indegree = [len(t.deps) for t in tasks]
    successors = [[] for _ in tasks]
    for i, task in enumerate(tasks):
        for dep in task.deps:
            if not 0 <= dep < len(tasks):
                raise InputError("invalid dependency index")
            successors[dep].append(i)
    ready = [i for i, degree in enumerate(indegree) if degree == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)
        order.append(i)
        for nxt in successors[i]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(ready, nxt)
    if len(order) != len(tasks):
        raise InputError("cyclic task graph")
    weights = [0.0] * len(tasks)
    for i in reversed(order):
        weights[i] = tasks[i].duration + max((weights[j] for j in successors[i]), default=0.0)
    return weights


def run_tasks(tasks: list[Task], capacities: dict[str, int], strategy="critical") -> list[Event]:
    if strategy not in ("critical", "source"):
        raise InputError("strategy must be critical or source")
    weights = critical_weights(tasks)
    for task in tasks:
        if not math.isfinite(task.duration) or task.duration <= 0:
            raise InputError("duration must be finite and positive")
        for resource, demand in task.demands.items():
            if resource not in capacities or demand < 1 or demand > capacities[resource]:
                raise InputError("invalid resource demand")
    available = dict(capacities)
    pending = set(range(len(tasks)))
    completed = set()
    running = []
    events = []
    now = 0.0
    while pending or running:
        candidates = sorted((i for i in pending if set(tasks[i].deps) <= completed),
                            key=lambda i: (-weights[i], i) if strategy == "critical" else (i,))
        for i in candidates:
            task = tasks[i]
            if all(available[r] >= n for r, n in task.demands.items()):
                pending.remove(i)
                for r, n in task.demands.items():
                    available[r] -= n
                end = now + task.duration
                if not math.isfinite(end) or end <= now:
                    raise InputError("time overflow or floating-point resolution loss")
                heapq.heappush(running, (end, i))
                events.append(Event(i, now, end))
        if not running:
            raise InputError("scheduler deadlock")
        now = running[0][0]
        while running and running[0][0] == now:
            _, i = heapq.heappop(running)
            completed.add(i)
            for r, n in tasks[i].demands.items():
                available[r] += n
    return sorted(events, key=lambda e: e.index)


def verify_events(tasks, capacities, events):
    """Independently validate scheduler output, including optional native output."""
    if len(events) != len(tasks) or {e.index for e in events} != set(range(len(tasks))):
        raise InputError("schedule is incomplete or has duplicate/unknown event indices")
    indexed = {e.index: e for e in events}
    changes = []
    for e in events:
        task = tasks[e.index]
        if not all(math.isfinite(x) for x in (e.start, e.end)) or e.start < 0 or e.end <= e.start:
            raise InputError("invalid event time")
        if not math.isclose(e.end - e.start, task.duration, rel_tol=1e-10, abs_tol=1e-9):
            raise InputError("event duration differs from cost model")
        if any(indexed[d].end > e.start + 1e-9 for d in task.deps):
            raise InputError("schedule violates dependency")
        changes.extend([(e.start, 1, e.index), (e.end, -1, e.index)])
    occupied = {key: 0 for key in capacities}
    for _, sign, i in sorted(changes):  # releases (-1) before allocations (+1)
        for key, n in tasks[i].demands.items():
            occupied[key] += sign * n
            if occupied[key] < 0 or occupied[key] > capacities[key]:
                raise InputError("schedule violates resource capacity")


def simulate(program: Program, profile: Profile, strategy="critical", native=None):
    checked = validate(program, profile).require()
    tasks, capacities = prepare(program, profile, checked)
    if native:
        from .native import run_native
        events = run_native(tasks, capacities, strategy, native)
    else:
        events = run_tasks(tasks, capacities, strategy)
    verify_events(tasks, capacities, events)
    makespan = max(e.end for e in events)
    busy = {key: 0.0 for key in capacities}
    for task in tasks:
        for key, n in task.demands.items():
            busy[key] += task.duration * n
    # Fixed-order sensitivity bounds; not a statistical confidence interval.
    # Recompute longest paths with resource-order edges from this schedule.
    # For v0.1, conservatively scale by the maximum declared per-task error.
    error = max(t.relative_error for t in tasks)
    report = {
        "schema": "tplmachine.prediction.v1", "program_hash": program.fingerprint,
        "profile_hash": profile.fingerprint, "environment": profile.environment,
        "target": profile.target, "unit": profile.unit, "strategy": strategy,
        "backend": "rust" if native else "python", "evidence": profile.evidence,
        "hardware_measured": False, "structurally_valid": True,
        "numerical_correctness": "not_checked", "hardware_safety": "not_certified",
        "makespan": makespan,
        "sensitivity_interval": [makespan * (1 - error), makespan * (1 + error)],
        "interval_kind": "declared_cost_sensitivity_not_confidence",
        "dependency_lower_bound": max(critical_weights(tasks)),
        "resource_utilization": {key: busy[key] / (makespan * capacities[key]) for key in busy},
        "total_work": sum(o.work for o in program.operations),
        "total_transfer_bytes": sum(o.transfer_bytes for o in program.operations),
        "operation_count": len(tasks),
        "events": [{**asdict(e), "id": tasks[e.index].id, "demands": tasks[e.index].demands} for e in events],
        "limitations": ["whole-op resource reservation", "whole-buffer access model",
                        "bank mapping is profile-declared, not inferred RNGD hardware",
                        "not a functional emulator or deployable NPU artifact"],
    }
    return report
