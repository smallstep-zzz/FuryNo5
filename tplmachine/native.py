"""Optional Rust scheduler subprocess. Same cost/validation model as Python.

No automatic download/build. The executable is trusted local code explicitly
selected by the caller. Results are independently checked in simulate.py.
"""
from __future__ import annotations
from pathlib import Path
import subprocess
from .io import InputError
from .simulate import Event, critical_weights


def run_native(tasks, capacities, strategy, executable):
    path = Path(executable).expanduser().resolve(strict=True)
    if not path.is_file():
        raise InputError("native executable is not a file")
    resources = sorted(capacities)
    indices = {key: i for i, key in enumerate(resources)}
    weights = critical_weights(tasks) if strategy == "critical" else [0.0] * len(tasks)
    lines = ["TPLM1", str(len(resources)), ",".join(str(capacities[r]) for r in resources), str(len(tasks))]
    for task, priority in zip(tasks, weights):
        deps = ",".join(str(x) for x in task.deps) or "-"
        demand = ",".join(f"{indices[r]}:{n}" for r, n in sorted(task.demands.items())) or "-"
        lines.append(f"{task.duration:.17g}\t{priority:.17g}\t{deps}\t{demand}")
    try:
        result = subprocess.run([str(path)], input="\n".join(lines) + "\n", text=True,
                                capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InputError(f"native scheduler failed: {exc}") from exc
    if result.returncode:
        raise InputError(f"native scheduler rejected input: {result.stderr[:1000]}")
    if len(result.stdout) > 1024 * 1024:
        raise InputError("native output too large")
    try:
        return [Event(int(i), float(start), float(end)) for i, start, end in
                (line.split() for line in result.stdout.splitlines())]
    except (ValueError, TypeError) as exc:
        raise InputError("invalid native event response") from exc
