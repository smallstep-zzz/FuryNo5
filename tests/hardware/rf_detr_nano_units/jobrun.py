#!/usr/bin/env python3
"""Run a heavy job with its resume information kept under /root/.cache/<user>/<date>_<summary>/.

usage: jobrun.py "작업 요약" -- COMMAND [ARGS...]      (run it inside `fury run -x --`)
       jobrun.py --pause  JOBDIR     criu dump of the running job into JOBDIR/criu (needs criu + CAP_CHECKPOINT_RESTORE)
       jobrun.py --resume JOBDIR     criu restore, or, without a dump, re-run job.json's command (resumes at compile-unit
                                     granularity through the SDK compile cache)

JOBDIR/job.json records what resuming needs: command, cwd, selected environment, pid, start/end, exit code, peak memory,
the SDK compile cache path and the output files named by --outputs. Large dumps go to JOBDIR/criu, never to the repo.
"""
import argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

USER = os.environ.get("FURY_USER") or next((p for p in Path.cwd().parts if p == "dongjin"), None) or "dongjin"
ROOT = Path("/root/.cache") / USER
KEEP_ENV = ("PYTHONPATH", "HF_HOME", "TMPDIR", "RAYON_NUM_THREADS", "FP32_PARTS", "OFFICIAL", "REWRITES", "OMP_NUM_THREADS")
SDK_CACHE = "/root/.cache/furiosa/compiler"


def slug(text):
    return re.sub(r"[^0-9A-Za-z가-힣]+", "-", text).strip("-")[:60] or "job"


def peak():
    try:
        return int(Path("/sys/fs/cgroup/memory.peak").read_text())
    except OSError:
        return None


def write(path, value):
    tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n"); tmp.replace(path)


def run(summary, command, outputs):
    job = ROOT / f"{time.strftime('%Y%m%d-%H%M')}_{slug(summary)}"
    job.mkdir(parents=True, exist_ok=False)
    (job / "criu").mkdir()
    info = {"summary": summary, "command": command, "cwd": os.getcwd(), "user": USER,
            "env": {k: os.environ[k] for k in KEEP_ENV if k in os.environ}, "started": time.strftime("%F %T"),
            "sdk_compile_cache": SDK_CACHE, "outputs": [str(Path(o).resolve()) for o in outputs], "state": "running"}
    write(job / "job.json", info)
    (job / "resume.sh").write_text("#!/bin/bash\n# Re-run; finished compile units come from the SDK compile cache.\n"
        f"cd {info['cwd']!r}\n" + "".join(f"export {k}={v!r}\n" for k, v in info["env"].items())
        + "exec " + " ".join(repr(c) for c in command) + "\n")
    (job / "resume.sh").chmod(0o755)
    proc = subprocess.Popen(command)
    info["pid"] = proc.pid
    write(job / "job.json", info)
    code = proc.wait()
    info.update(state="done" if code == 0 else "failed", exit_code=code, ended=time.strftime("%F %T"), peak_memory_bytes=peak())
    write(job / "job.json", info)
    print(f"jobrun: {info['state']} (exit {code}); resume info in {job}", flush=True)
    return code


def criu_ready():
    if not shutil.which("criu"):
        return "criu is not installed"
    caps = int(Path("/proc/self/status").read_text().split("CapEff:")[1].split()[0], 16)
    if not (caps >> 40 & 1 or caps >> 21 & 1):
        return "no CAP_CHECKPOINT_RESTORE / CAP_SYS_ADMIN in this container"
    return None


def pause(job):
    job = Path(job); info = json.loads((job / "job.json").read_text())
    problem = criu_ready()
    if problem:
        sys.exit(f"cannot pause: {problem}. Nothing was stopped; the job keeps running.")
    code = subprocess.call(["criu", "dump", "-t", str(info["pid"]), "-D", str(job / "criu"), "--shell-job",
                            "--tcp-established", "--file-locks", "-v2", "-o", str(job / "criu/dump.log")])
    info["state"] = "paused" if code == 0 else "pause_failed"; write(job / "job.json", info)
    sys.exit(code)


def resume(job):
    job = Path(job); info = json.loads((job / "job.json").read_text())
    if info.get("state") == "paused":
        problem = criu_ready()
        if problem:
            sys.exit(f"cannot restore the dump: {problem}")
        sys.exit(subprocess.call(["criu", "restore", "-D", str(job / "criu"), "--shell-job", "--tcp-established",
                                  "--file-locks", "-v2", "-o", str(job / "criu/restore.log")]))
    os.execv(str(job / "resume.sh"), [str(job / "resume.sh")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause"); ap.add_argument("--resume"); ap.add_argument("--outputs", action="append", default=[])
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.pause:
        pause(a.pause)
    elif a.resume:
        resume(a.resume)
    else:
        rest = a.rest
        if len(rest) < 3 or rest[1] != "--":
            sys.exit(__doc__)
        sys.exit(run(rest[0], rest[2:], a.outputs))
