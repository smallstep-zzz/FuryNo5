"""Check a built tiny decoder on RNGD, with a CPU oracle and per-call SDK traces.

    python verify_tiny.py ./tiny-decoder --out ./tiny-evidence
"""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from build_tiny_decoder import TinyDecoder, inputs
from fxbx_decode import GreedyDecoder


def verify(root, evidence, report):
    import torch
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from fxbx import GraphFXB, SafeTensorWeights
    from tplmachine.verified_worker import trace_evidence

    torch.set_num_threads(1)
    os.environ["FXBX_TRACE_STEPS"] = "1"
    os.environ["FURIOSA_REQUIRE_NPU"] = "1"
    reference = TinyDecoder().eval()
    weights = SafeTensorWeights(root / "weights.safetensors")
    with GraphFXB(root / "model.fxbx", weights=weights) as session:
        report["sdk_cpu_fallback_enabled"] = bool(get_cpu_fallback())
        if report["sdk_cpu_fallback_enabled"]:
            raise RuntimeError("CPU fallback is enabled")
        decoder = GreedyDecoder(session)
        # First run exercises the same sampling and state-allocation paths as the CLI.
        with decoder.request([2], max_new_tokens=4) as tokens:
            report["generated_ids"] = list(tokens)
        if report["generated_ids"] != [3, 4, 5, 6]:
            raise ValueError("Unexpected greedy token IDs")

        with session.new_state() as state, torch.no_grad():
            previous = None
            token = 2
            for position in range(4):
                entry = "prefill" if position == 0 else "decode"
                ids, pos, history = inputs(token, position, previous)
                expected, previous = reference(ids, pos, history)
                trace = evidence / f"{position}-{entry}.json"
                with Profiler(str(trace)):
                    (output,) = session.run(entry, (ids, pos), state=state)
                row = {"entry": entry, "position": position, "trace": trace.name}
                report["calls"].append(row)
                events = json.loads(trace.read_text())["traceEvents"]
                row.update(trace_evidence(events, entry, session.plan["entries"][entry]))
                row["npu_task_events"] = sum("::Task::execution_plan::" in e.get("name", "") for e in events)
                if not row["npu_steps"]:
                    raise ValueError("No compute task recorded for this call")
                row["max_abs_logits"] = float((expected.float() - output.float()).abs().max())
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                # Diagnostic access to the existing state loan. The example has exactly one slot.
                (slot,) = state._tensors.values()
                row["state_device"] = str(slot.device)
                if slot.device.type != "furiosa":
                    raise ValueError("Recurrent state left the NPU")
                actual_state = slot.cpu()
                row["max_abs_state"] = float((previous.float() - actual_state.float()).abs().max())
                torch.testing.assert_close(actual_state, previous, rtol=0, atol=0)
                token = int(expected.argmax().item())

        os.environ.pop("FXBX_TRACE_STEPS", None)
        start = perf_counter()
        with decoder.request([2], max_new_tokens=4) as tokens:
            replay = list(tokens)
        report["warm_request_ms"] = (perf_counter() - start) * 1000
        if replay != report["generated_ids"]:
            raise ValueError("Clean request replay changed tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "calls": []}
    try:
        verify(args.directory, args.out, report)
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        output = json.dumps(report, indent=2)
        (args.out / "result.json").write_text(output + "\n")
        print(output, flush=True)


if __name__ == "__main__":
    main()
