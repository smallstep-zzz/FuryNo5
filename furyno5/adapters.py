"""Version-declared schedule observation and opt capture; no guessed vendor parser."""
from __future__ import annotations
from pathlib import Path
import os
import re
import signal
import subprocess
import time
from .io import InputError, digest, file_digest, write_json
from .ir import fields, name, number


def _at(obj, path):
    if not isinstance(path, list) or len(path) > 16 or any(not isinstance(k, str) or not k for k in path):
        raise InputError("field path must be a list of 0..16 nonempty object keys")
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            raise InputError(f"schedule field is missing: {'.'.join(path)}")
        obj = obj[key]
    return obj


def inspect_schedule(raw, mapping):
    """Observe explicitly mapped timestamps. NO inferred DAG/memory semantics.

This adapter is intentionally separate from Program.parse: an incomplete
vendor timeline is insufficient evidence to reschedule or approve a kernel.
"""
    fields(mapping, ("schema", "source_revision", "unit", "events_path", "id_path", "start_path", "duration_path", "lane_path"), where="timeline mapping")
    if mapping["schema"] != "tplmachine.timeline-mapping.v1" or mapping["unit"] not in ("cycles", "ns"):
        raise InputError("unsupported mapping schema/unit")
    name(mapping["source_revision"], "source_revision")
    source = _at(raw, mapping["events_path"])
    if not isinstance(source, list) or not 1 <= len(source) <= 100000:
        raise InputError("timeline must have 1..100000 events")
    events, ids, lanes = [], set(), {}
    for item in source:
        identifier = name(_at(item, mapping["id_path"]), "event id")
        lane = name(_at(item, mapping["lane_path"]), "lane")
        if identifier in ids:
            raise InputError("duplicate timeline event id")
        ids.add(identifier)
        start = number(_at(item, mapping["start_path"]), "event start")
        duration = number(_at(item, mapping["duration_path"]), "event duration", positive=True)
        end = number(start + duration, "event end", positive=True)
        if end <= start:
            raise InputError("timeline resolution loss")
        events.append({"id": identifier, "lane": lane, "start": start, "end": end})
        lanes.setdefault(lane, []).append((start, end))
    beginning, ending = min(x["start"] for x in events), max(x["end"] for x in events)
    busy = {}
    for lane, intervals in lanes.items():
        combined = []
        for lo, hi in sorted(intervals):
            if combined and lo <= combined[-1][1]:
                combined[-1][1] = max(combined[-1][1], hi)
            else:
                combined.append([lo, hi])
        busy[lane] = sum(hi - lo for lo, hi in combined)
    return {"schema": "tplmachine.timeline-observation.v1", "source_hash": digest(raw),
            "mapping_hash": digest(mapping), "declared_source_revision": mapping["source_revision"],
            "unit": mapping["unit"], "window_start": beginning, "window_end": ending,
            "span": ending - beginning, "lane_busy_union": busy, "events": events,
            "evidence": "caller_supplied_timeline_not_hardware_measurement",
            "rescheduling_allowed": False, "structural_validation": "unavailable_without_DAG_and_memory_IR"}


def compile_command(project, kernel, out_dir, package=None):
    root = Path(project).expanduser().resolve(strict=True)
    if not (root / "Cargo.toml").is_file():
        raise InputError("project does not contain Cargo.toml")
    if not isinstance(kernel, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:]*", kernel):
        raise InputError("kernel must be one explicit Rust symbol/filter")
    out = Path(out_dir).expanduser().resolve()
    command = ["cargo", "furiosa-opt", "compile", "--exact", kernel,
               "--dump-schedule", str(out / "schedule.json"), "--dump-visa", str(out / "kernel.visa")]
    if package is not None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", package):
            raise InputError("invalid package name")
        command += ["-p", package]
    return root, out, command


def capture(project, kernel, out_dir, *, package=None, allow_build_scripts=False, timeout=300):
    if not allow_build_scripts:
        raise InputError("cargo may execute build.rs/proc macros; --allow-build-scripts requires a trusted source tree")
    if os.name != "posix":
        raise InputError("compiler capture requires a POSIX host; core simulator is portable")
    number(timeout, "timeout", positive=True)
    if timeout > 3600:
        raise InputError("capture timeout exceeds limit")
    root, out, command = compile_command(project, kernel, out_dir, package)
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        version=subprocess.run(['cargo','furiosa-opt','--version'],cwd=root,
                               capture_output=True,text=True,check=True,timeout=10).stdout.strip()
    except (OSError,subprocess.SubprocessError) as exc:
        raise InputError('cannot establish installed compiler identity; no toolchain changes requested') from exc
    with (out / "compiler.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            raise InputError(f"compiler not available; existing SDK/toolchain will NOT be installed or changed: {exc}") from exc
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise InputError("compiler timeout; process group stopped; inspect compiler.log") from exc
    artifacts = {}
    for filename in ("schedule.json", "kernel.visa"):
        path = out / filename
        if path.is_file():
            artifacts[filename] = {"sha256": file_digest(path), "bytes": path.stat().st_size}
    report = {"schema": "tplmachine.capture.v1", "command": command, "returncode": code,
              "compiler_version":version,"parser_version":"raw-capture-v1",
              "backend":"furiosa_opt_native","measurement_scope":"compile_only",
              "compile_wall_seconds": time.monotonic() - started, "artifacts": artifacts,
              "npu_execution_requested": False, "native_format_parsed": False,
              "success": code == 0 and len(artifacts) == 2}
    write_json(out / "capture.json", report)
    if not report["success"]:
        raise InputError("compile failed or required artifacts missing; inspect capture.json and compiler.log")
    return report
