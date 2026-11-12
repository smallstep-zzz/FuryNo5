"""Compare the aligned FP32 LayerNorm stages to native CPU and captured output."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tplmachine.sam_fp32_norm_reference import FMA_SITES, fp32_layer_norm_reference


def bit_delta(actual, expected):
    bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
    actual = actual.contiguous().view(bits).flatten()
    expected = expected.contiguous().view(bits).flatten()
    mismatch = actual != expected
    count = int(mismatch.sum())
    if not count:
        return 0, None
    first = int(mismatch.to(torch.uint8).argmax())
    mask = (1 << torch.iinfo(bits).bits) - 1
    return count, {"index": first, "actual": hex(int(actual[first]) & mask),
                   "expected": hex(int(expected[first]) & mask)}


@torch.inference_mode()
def main(root, rows, all_fixtures):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    fixtures = sorted(root.glob("norm-[0-9][0-9].pt")) if all_fixtures else [root / "norm-00.pt"]
    if not fixtures:
        raise ValueError(f"no LayerNorm fixtures in {root}")
    started = time.perf_counter()
    mismatches = Counter()
    total_rows = 0
    first_failure = None
    ablations = {}
    for index, path in enumerate(fixtures):
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        x, weight, bias, ref = (data[key] for key in ("x", "weight", "bias", "ref"))
        width = x.shape[-1]
        if rows:
            x = x.reshape(-1, width)[:rows]
            ref = ref.reshape(-1, width)[:rows]
        native_y, native_mean, native_rstd = torch.native_layer_norm(x, (width,), weight, bias, 1e-5)
        candidate = fp32_layer_norm_reference(x, weight, bias)
        total_rows += x.numel() // width
        stages = {
            "native_vs_capture": (native_y, ref),
            "mean": (candidate.mean, native_mean),
            "rstd": (candidate.rstd, native_rstd),
            "fp32_output": (candidate.y, native_y),
            "bf16_output": (candidate.y.bfloat16(), native_y.bfloat16()),
        }
        for stage, (actual, expected) in stages.items():
            count, first = bit_delta(actual, expected)
            mismatches[stage] += count
            if count and first_failure is None:
                first_failure = {"fixture": path.name, "stage": stage, **first}
        if index == 0:
            for site in FMA_SITES:
                ablated = fp32_layer_norm_reference(x, weight, bias, unfused_site=site)
                ablations[site] = {
                    "mean": bit_delta(ablated.mean, native_mean)[0],
                    "variance_vs_candidate": bit_delta(ablated.variance, candidate.variance)[0],
                    "rstd": bit_delta(ablated.rstd, native_rstd)[0],
                    "fp32_output": bit_delta(ablated.y, native_y)[0],
                    "bf16_output": bit_delta(ablated.y.bfloat16(), native_y.bfloat16())[0],
                }

    print(json.dumps({
        "status": "failed" if first_failure else "verified",
        "torch": torch.__version__,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "fixtures": len(fixtures),
        "rows": total_rows,
        "bit_mismatches": mismatches,
        "first_failure": first_failure,
        "first_fixture_fma_ablations": ablations,
        "npu_execution": "untested",
        "wall_s": time.perf_counter() - started,
    }, indent=2))
    return int(first_failure is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--rows", type=int, default=16, help="rows per fixture (0 checks every row)")
    parser.add_argument("--all", action="store_true", help="check all retained norm fixtures")
    args = parser.parse_args()
    if args.rows < 0:
        parser.error("--rows must be nonnegative")
    raise SystemExit(main(args.root, args.rows, args.all))
