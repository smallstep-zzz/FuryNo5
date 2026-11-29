"""RF-DETR-Nano BF16 as 3 SDK compile units on the NPU: [A+B] -> [decoder layer 0] -> [decoder layer 1 + heads].

Measures the whole chain (host->device, three units, device->host between them), first call and 3 warmups excluded,
and checks detections against the FP32 CPU model.
"""
import json, statistics, sys, tempfile, time
from types import SimpleNamespace
import torch
sys.path.insert(0, "/root/dongjin/rfbuild")
torch.set_num_threads(4)
from common import Detector, sample_pixels, REPO, REV
from stages import Stages
import tplmachine.public_decompositions as pd
import custom_decomps

EXTRA = [e for e in open("/root/dongjin/rfbuild/extra_decomps.txt").read().split() if e]
_orig = pd.inference_decompositions


def _patched(preserve_ops=()):
    table = _orig(preserve_ops)
    table.update(torch._decomp.get_decompositions([eval("torch.ops.aten." + e) for e in EXTRA]))
    table.update(custom_decomps.TABLE)
    return table


pd.inference_decompositions = _patched
from tplmachine.direct_runtime import prepare_model

x = sample_pixels()
import os
FP32_PARTS = tuple(p for p in os.environ.get("FP32_PARTS", "").split(",") if p)
st = Stages(fp32=FP32_PARTS)


class Chain(torch.nn.Module):
    def __init__(self, *parts):
        super().__init__()
        self.parts = torch.nn.ModuleList(parts)

    def forward(self, *args):
        for part in self.parts:
            args = part(*args)
            args = args if isinstance(args, tuple) else (args,)
        return args


unit_defs = [("AB", Chain(st.a(), st.b())), ("G", st.layer(0)), ("JF", Chain(st.layer(1, final_norm=True), st.f()))]
with torch.no_grad():
    example, cpu_outputs = x, []
    examples = []
    args = (x,)
    for name, mod in unit_defs:
        examples.append(tuple(t.contiguous() for t in args))
        args = mod(*examples[-1]); args = args if isinstance(args, tuple) else (args,)
        cpu_outputs.append(args)
cpu_logits, cpu_boxes_t = cpu_outputs[-1]

result = {"units": [u[0] for u in unit_defs], "fp32_parts": list(FP32_PARTS)}
units = []
for (name, mod), ex in zip(unit_defs, examples):
    t = time.perf_counter()
    root = tempfile.mkdtemp(prefix=f"pipe_{name}_", dir="/root/dongjin/rfbuild/artifacts")
    units.append(prepare_model(mod, ex, artifact_root=root))
    result[f"prepare_{name}_s"] = round(time.perf_counter() - t, 1)


def run(pixels):
    args = (pixels,)
    for unit in units:
        args = unit(*[a.contiguous() for a in args])
    return args


with torch.no_grad():
    out = run(x)
    result["max_abs_diff_vs_cpu_chain"] = [float((o.float() - r.float()).abs().max()) for o, r in zip(out, (cpu_logits, cpu_boxes_t))]
    for _ in range(3):
        run(x)
    times = []
    for _ in range(300):
        t = time.perf_counter(); out = run(x); times.append((time.perf_counter() - t) * 1000)
result.update(median_ms=round(statistics.median(times), 3), p95_ms=round(sorted(times)[284], 3), fps=round(1000 / statistics.median(times), 1))

# detection-level check against the FP32 CPU model
from transformers import AutoImageProcessor
proc = AutoImageProcessor.from_pretrained(REPO, revision=REV)


def dets(l, b):
    r = proc.post_process_object_detection(SimpleNamespace(logits=l, pred_boxes=b), threshold=0.3, top_k=300, target_sizes=[(512, 512)])[0]
    return [round(float(v), 3) for v in r["scores"]], [[round(float(c), 1) for c in box] for box in r["boxes"]]


with torch.no_grad():
    fl, fb = Detector(torch.float32)(x)
result["fp32_cpu_dets"] = dets(fl, fb)
result["npu_dets"] = dets(out[0].float(), out[1].float().transpose(-1, -2))
print("RESULT " + json.dumps(result))
for unit in units:
    unit.close()
