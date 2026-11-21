"""Check the shutdown retest logs in the server-3 validation directory."""
import json
from pathlib import Path
import re


def check_logs(paths):
    text = "\n".join(path.read_text() for path in paths)
    failures = [line for line in text.splitlines() if any(
        marker in line.lower() for marker in (
            "traceback (most recent", "logging error", "force-kill", "force kill",
            "i/o operation on closed file", "cannot access accelerator device",
        )
    )]
    return {"logs": [str(path) for path in paths], "errors": failures,
            "worker_manager_stopped": "MPClient: engine manager stopped" in text,
            "cleanup_completed": "MPClient: complete" in text}


def servers(log_file):
    run = Path(Path(log_file).read_text().splitlines()[0])
    return run, json.loads((run / "report.json").read_text())


def main():
    cli_log = Path("shutdown-validated-cli.log")
    cli_dir = Path(re.search(r"diagnostics: /work/([^/]+)/runtime.log", cli_log.read_text())[1])
    cli = check_logs([cli_log, cli_dir / "runtime.log"])
    sample = json.loads((cli_dir / "result.json").read_text())
    cli.update(text=sample["text"], correct=sample["text"] == "2 + 2 = 4." and sample["finish_reason"] == "stop",
               smi_after=Path("shutdown-validated-cli-smi.txt").read_text())
    official_dir, official = servers("shutdown-fixed-http.log")
    http = check_logs([official_dir / "service.log"])
    http.update(correct=official["status"] == "passed" and official["launcher_exitcode"] == 0,
                smi_after=official["smi_after"], requests=len(official["requests"] + official["concurrent"]))
    fxbx_dir, fxbx = servers("shutdown-validated-fxbx-http.log")
    native = check_logs([fxbx_dir / "service.log", fxbx_dir / "runtime/runtime.log"])
    native.update(correct=fxbx["status"] == "passed" and fxbx["launcher_exitcode"] == 0,
                  smi_after=fxbx["smi_after"], requests=len(fxbx["requests"]))
    results = {"cli": cli, "official_http": http, "fxbx_http": native}
    print(json.dumps(results, indent=2))
    return all(row["correct"] and row["worker_manager_stopped"] and row["cleanup_completed"]
               and not row["errors"] and "npu2:" not in row["smi_after"] for row in results.values())


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
