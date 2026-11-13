"""Replay captured FP32 LayerNorm fixtures through one resident research runner.

Each fixture is a tensor-only .pt with x, weight, bias, and ref. Uploads,
warmup, and the host readback for bit checks sit outside the profiled calls.
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from statistics import median
from time import perf_counter

import torch

from probe_sam_fp32_norm_reference import bit_delta
from tplmachine.sam_fp32_norm_reference import FMA_SITES, fp32_layer_norm_reference


def trace_counts(path):
    events = json.loads(path.read_text())["traceEvents"]
    names = Counter(event.get("name", "") for event in events)
    tasks = {name: count for name, count in names.items() if "::Task" in name}
    return {
        "npu_tasks": sum(tasks.values()),
        "ordered_stages": sorted({name.rsplit("ordered_ln::", 1)[1]
                                  for name in tasks if "ordered_ln::" in name}),
        "cpu_routes": sum(count for name, count in names.items()
                          if name in ("run_by_cpu", "run_on_cpu", "cpu_fallback")),
        "host_tensor_transfers": sum(count for name, count in names.items()
                                     if re.match(r"^npu\d+::(?:h2d|d2h)(?:::|$)", name)),
    }


def profile_resident(trace, operation, synchronize, device, profiler):
    with profiler(str(trace)):
        started = perf_counter()
        tensors = operation()
        synchronize()
        seconds = perf_counter() - started
    if any(tensor.device != device for tensor in tensors):
        raise RuntimeError("profiled operation returned a host tensor")
    return tensors, trace_counts(trace) | {"seconds": seconds, "trace": trace.name}


def resident_mismatches(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("resident result differs from the expected shape or dtype")
    return bit_delta(actual.cpu(), expected)[0]


@torch.inference_mode()
def run(prepared, output, fixtures, eps):
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import npu_lock
    from tplmachine.research.ordered_layer_norm import OrderedLayerNorm

    if not fixtures or not math.isfinite(eps) or eps <= 0:
        raise ValueError("expected fixtures and a finite positive epsilon")
    output.mkdir(parents=True, exist_ok=False)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    sdk.config.set_cpu_fallback(False)
    expected_stages = set(FMA_SITES) | {"rstd", "sqrt_residual"}
    report = {"status": "running", "scope": "isolated resident LayerNorm and BF16 cast",
              "prepared": str(prepared.resolve()), "torch": torch.__version__,
              "expected_cases": len(fixtures), "eps": eps, "cases": []}
    started = perf_counter()

    def save():
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    try:
        with npu_lock():
            runner = OrderedLayerNorm(prepared, trace=True)
            sync = sdk.current_stream(runner.device).synchronize
            report["geometry"] = [runner.rows, runner.width]
            for index, fixture in enumerate(fixtures):
                data = torch.load(fixture, map_location="cpu", weights_only=True, mmap=True)
                x, weight, bias, captured = (data[key] for key in ("x", "weight", "bias", "ref"))
                if x.shape[-1] != runner.width or x.numel() != runner.rows * runner.width:
                    raise ValueError(f"{fixture} differs from the prepared geometry")
                native = torch.native_layer_norm(x, (runner.width,), weight, bias, eps)
                expected = fp32_layer_norm_reference(x, weight, bias, eps)
                errors = {"native_vs_capture": bit_delta(native[0], captured)[0],
                          "cpu_mean": bit_delta(expected.mean, native[1])[0],
                          "cpu_rstd": bit_delta(expected.rstd, native[2])[0],
                          "cpu_output": bit_delta(expected.y, native[0])[0]}
                row = {"fixture": str(fixture), "shape": list(x.shape), "stride": list(x.stride()),
                       "bit_mismatches": errors}
                report["cases"].append(row)
                if any(errors.values()):
                    raise ValueError(f"{fixture} disagrees with the CPU reference")

                resident = tuple(tensor.contiguous().to(runner.device) for tensor in (x, weight, bias))
                sync()
                if index == 0:
                    warmup_started = perf_counter()
                    warmup = runner(*resident, eps)
                    warm_cast = warmup.y.bfloat16()
                    sync()
                    del warmup, warm_cast
                    report["warmup_s"] = perf_counter() - warmup_started
                actual, row["layer_norm"] = profile_resident(
                    output / f"{index:03d}-norm.trace.json", lambda: runner(*resident, eps),
                    sync, runner.device, Profiler,
                )
                bf16, row["bf16_cast"] = profile_resident(
                    output / f"{index:03d}-cast.trace.json", lambda: (actual.y.bfloat16(),),
                    sync, runner.device, Profiler,
                )
                errors.update({name: resident_mismatches(got, want)
                               for name, got, want in zip(expected._fields, actual, expected)})
                errors["bf16_output"] = resident_mismatches(bf16[0], native[0].bfloat16())
                row["missing_stages"] = sorted(expected_stages - set(row["layer_norm"]["ordered_stages"]))
                row["cpu_fallback_enabled"] = sdk.config.get_cpu_fallback()
                row["passed"] = (not any(errors.values()) and not row["missing_stages"]
                                 and row["cpu_fallback_enabled"] is False
                                 and all(trace["npu_tasks"] > 0 and not trace["cpu_routes"]
                                         and not trace["host_tensor_transfers"]
                                         for trace in (row["layer_norm"], row["bf16_cast"])))
                save()
                print(json.dumps(row), flush=True)
                del actual, bf16, resident
        report["status"] = "verified" if all(row["passed"] for row in report["cases"]) else "failed"
        report["resident_norm_median_s"] = median(row["layer_norm"]["seconds"] for row in report["cases"])
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report["wall_s"] = perf_counter() - started
        save()
    return int(report["status"] != "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fixtures", type=Path, nargs="+")
    parser.add_argument("--eps", type=float, default=1e-5)
    args = parser.parse_args()
    os.environ["FURIOSA_TORCH_PROFILE"] = "trace"
    torch.set_num_threads(4)
    raise SystemExit(run(args.prepared, args.output, args.fixtures, args.eps))
