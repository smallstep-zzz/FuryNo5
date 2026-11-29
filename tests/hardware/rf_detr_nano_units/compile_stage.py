"""Compile one fused group of RF-DETR-Nano stages as ONE SDK compile unit and time it on the NPU.

usage: compile_stage.py GROUP   where GROUP is a concatenation of A B C, e.g. A, BC, ABC
"""
import json, re, statistics, sys, tempfile, time
import torch
sys.path.insert(0, "/root/dongjin/rfbuild")
torch.set_num_threads(4)
group = sys.argv[1]
from common import sample_pixels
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

x = sample_pixels()
st = Stages()
mods = {"A": st.a(), "B": st.b(), "D": st.d(), "E": st.e(), "F": st.f(), "G": st.layer(0), "J": st.layer(1, final_norm=True), "H": st.layer(1, final_norm=True), "I": st.layer(1), "K": st.part("self"), "L": st.part("cross"), "M": st.part("mlp"), "N": st.part("core"), "O": st.part("tail")}


class Chain(torch.nn.Module):
    def __init__(self, names):
        super().__init__()
        self.names = names
        self.parts = torch.nn.ModuleList(mods[n] for n in names)

    def forward(self, *args):
        for part in self.parts:
            args = part(*args)
            args = args if isinstance(args, tuple) else (args,)
        return args


# example inputs for the first stage of the group, from the CPU chain
with torch.no_grad():
    feats = mods["A"](x)
    bout = mods["B"](feats)
    dout = mods["D"](*bout)
    g_out = mods["G"](*bout)
inputs = {"A": (x,), "B": (feats,), "D": bout, "E": dout, "F": dout, "G": bout, "J": g_out, "H": bout, "I": bout, "K": bout, "L": bout, "M": bout, "N": bout, "O": (bout[0], bout[1], torch.cat([bout[0]] * 2, 1))}[group[0]]
inputs = tuple(t.contiguous() for t in inputs)
model = Chain(group).eval()
with torch.no_grad():
    ref = model(*inputs)
res = {"group": group, "extra_decompositions": EXTRA}
try:
    from tplmachine.direct_runtime import prepare_model
    root = tempfile.mkdtemp(prefix=f"rf_{group}_", dir="/root/dongjin/rfbuild/artifacts")
    t = time.perf_counter()
    import os
    official = [f for f in os.environ.get("OFFICIAL", "").split(",") if f]
    res["official_kernels"] = official
    rewrites = [f for f in os.environ.get("REWRITES", "").split(",") if f]
    res["rewrites"] = rewrites
    prepared = prepare_model(model, inputs, artifact_root=root, **({"official_kernels": official} if official else {}), **({"rewrites": rewrites} if rewrites else {}))
    res["routed"] = prepared.report.get("official_kernels", {}).get("routed")
    res["prepare_s"] = round(time.perf_counter() - t, 1)
    with torch.no_grad():
        out = prepared(*inputs)
        for _ in range(3):
            prepared(*inputs)
        times = []
        for _ in range(200):
            t = time.perf_counter(); out = prepared(*inputs); times.append((time.perf_counter() - t) * 1000)
    res["median_ms"] = round(statistics.median(times), 3)
    res["max_abs_diff_vs_cpu"] = [float((o.float() - r.float()).abs().max()) for o, r in zip(out, ref)]
    prepared.close()
except Exception as exc:
    res["error"] = f"{type(exc).__name__}: {str(exc)[-3000:]}"
print("RESULT " + json.dumps(res))
