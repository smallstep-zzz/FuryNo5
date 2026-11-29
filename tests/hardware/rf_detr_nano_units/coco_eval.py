"""COCO val2017 (5000 images) AP of the 3-unit RF-DETR-Nano BF16 NPU pipeline vs the original FP32 CPU model.

Pinned original processor, top-300 postprocessing with no score threshold, COCOeval bbox (maxDets 100).
usage: coco_eval.py [N_IMAGES]
"""
import json, sys, time, tempfile
from types import SimpleNamespace
import torch
sys.path.insert(0, "/root/dongjin/rfbuild")
torch.set_num_threads(4)
from PIL import Image
from common import Detector, REPO, REV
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
from transformers import AutoImageProcessor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

limit = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
proc = AutoImageProcessor.from_pretrained(REPO, revision=REV)
coco = COCO("/root/dongjin/coco/annotations/instances_val2017.json")
ids = sorted(coco.getImgIds())[:limit]
cat_ids = set(coco.getCatIds())
id2label = json.load(open("/root/dongjin/hf/hub/models--Roboflow--rf-detr-nano/snapshots/%s/config.json" % REV))["id2label"]
names = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
print("label->COCO name check:", [(k, id2label[k], names.get(int(k))) for k in list(id2label)[:3]], flush=True)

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


x0 = proc(images=Image.open("/root/dongjin/rfbuild/../rfdetr/sample.png").convert("RGB"), return_tensors="pt")["pixel_values"].contiguous()
defs = [Chain(st.a(), st.b()), st.layer(0), Chain(st.layer(1, final_norm=True), st.f())]
examples, args = [], (x0,)
with torch.no_grad():
    for mod in defs:
        examples.append(tuple(t.contiguous() for t in args))
        args = mod(*examples[-1]); args = args if isinstance(args, tuple) else (args,)
units = [prepare_model(m, ex, artifact_root=tempfile.mkdtemp(prefix="coco_", dir="/root/dongjin/rfbuild/artifacts")) for m, ex in zip(defs, examples)]
fp32 = Detector(torch.float32)


def npu(pixels):
    a = (pixels,)
    for u in units:
        a = u(*[t.contiguous() for t in a])
    return a[0].float(), a[1].float().transpose(-1, -2)


def rows(image_id, logits, boxes, size):
    r = proc.post_process_object_detection(SimpleNamespace(logits=logits, pred_boxes=boxes), threshold=0.0, top_k=300,
                                           target_sizes=[size])[0]
    out = []
    for s, l, b in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist()):
        if l in cat_ids:
            out.append({"image_id": image_id, "category_id": l, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": s})
    return out


res_fp32, res_npu, t0 = [], [], time.time()
with torch.no_grad():
    for i, image_id in enumerate(ids):
        info = coco.loadImgs(image_id)[0]
        with Image.open("/root/dongjin/coco/val2017/" + info["file_name"]) as im:
            pixels = proc(images=im.convert("RGB"), return_tensors="pt")["pixel_values"].contiguous()
        size = (info["height"], info["width"])
        fl, fb = fp32(pixels)
        res_fp32 += rows(image_id, fl, fb, size)
        nl, nb = npu(pixels)
        res_npu += rows(image_id, nl, nb, size)
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(ids)} images, {time.time() - t0:.0f}s", flush=True)
for u in units:
    u.close()
summary = {"images": len(ids), "fp32_parts": list(FP32_PARTS)}
for name, res in (("fp32_cpu", res_fp32), ("npu_3unit_bf16", res_npu)):
    tag = "-".join(FP32_PARTS) or "base"
    json.dump(res, open(f"/root/dongjin/coco/dets_{name}_{tag}.json", "w"))
    ev = COCOeval(coco, coco.loadRes(res), "bbox")
    ev.params.imgIds = ids
    ev.evaluate(); ev.accumulate(); ev.summarize()
    summary[name] = {"AP": round(100 * ev.stats[0], 4), "AP50": round(100 * ev.stats[1], 4), "AP75": round(100 * ev.stats[2], 4)}
summary["delta_AP"] = round(summary["npu_3unit_bf16"]["AP"] - summary["fp32_cpu"]["AP"], 4)
print("RESULT " + json.dumps(summary), flush=True)
