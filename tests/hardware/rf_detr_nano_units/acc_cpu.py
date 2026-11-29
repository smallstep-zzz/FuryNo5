"""CPU COCO AP of the 3-unit chain [A+B] -> [layer 0] -> [layer 1 + heads] under FP32-part variants.

usage: acc_cpu.py N_IMAGES VARIANT...   VARIANT: base | comma list of pos,loc,prop,box | fp32 (original FP32 model)
"""
import json, sys, time
from types import SimpleNamespace
import torch
sys.path.insert(0, "/root/dongjin/rfbuild")
torch.set_num_threads(8)
from PIL import Image
from common import Detector, REPO, REV
from stages import Stages
from transformers import AutoImageProcessor
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

limit, variants = int(sys.argv[1]), sys.argv[2:]
proc = AutoImageProcessor.from_pretrained(REPO, revision=REV)
coco = COCO("/root/dongjin/coco/annotations/instances_val2017.json")
ids = sorted(coco.getImgIds())[:limit]
cats = set(coco.getCatIds())
pixels = {}
for image_id in ids:
    info = coco.loadImgs(image_id)[0]
    with Image.open("/root/dongjin/coco/val2017/" + info["file_name"]) as im:
        pixels[image_id] = (proc(images=im.convert("RGB"), return_tensors="pt")["pixel_values"].contiguous(), (info["height"], info["width"]))


def chain(st):
    a, b, g, j, f = st.a(), st.b(), st.layer(0), st.layer(1, final_norm=True), st.f()
    def run(x):
        h, r, s = g(*b(a(x)))
        lg, bt = f(*j(h, r, s))
        return lg.float(), bt.float().transpose(-1, -2)
    return run


summary = {"images": limit}
for variant in variants:
    if variant == "fp32":
        det = Detector(torch.float32); run = lambda x: det(x)
    else:
        st = Stages(fp32=() if variant == "base" else variant.split(",")); run = chain(st)
    rows, t = [], time.time()
    with torch.no_grad():
        for image_id, (x, size) in pixels.items():
            logits, boxes = run(x)
            r = proc.post_process_object_detection(SimpleNamespace(logits=logits, pred_boxes=boxes), threshold=0.0,
                                                   top_k=300, target_sizes=[size])[0]
            rows += [{"image_id": image_id, "category_id": l, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": s}
                     for s, l, b in zip(r["scores"].tolist(), r["labels"].tolist(), r["boxes"].tolist()) if l in cats]
    ev = COCOeval(coco, coco.loadRes(rows), "bbox"); ev.params.imgIds = ids
    ev.evaluate(); ev.accumulate(); ev.summarize()
    summary[variant] = {"AP": round(100 * ev.stats[0], 3), "AP50": round(100 * ev.stats[1], 3), "AP75": round(100 * ev.stats[2], 3),
                        "s": round(time.time() - t)}
    print("VARIANT " + json.dumps({variant: summary[variant]}), flush=True)
print("RESULT " + json.dumps(summary), flush=True)
