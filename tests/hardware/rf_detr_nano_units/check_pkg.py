import sys, json, time, statistics
from pathlib import Path
import torch
from fxbex.runtime import Session
pkg = sys.argv[1]
t = time.perf_counter()
with Session(Path(pkg)) as s:
    print("loaded", round(time.perf_counter() - t, 2), "s; adapter", type(s.adapter).__name__)
    a = Path("/root/dongjin/rfdetr/sample.png")
    r1 = s.adapter.predict({"image": str(a), "threshold": 0.3})
    r2 = s.adapter.predict({"image": str(a), "threshold": 0.3})
    print("first/second", json.dumps(r1)[:300]); print("same", r1 == r2)
    px = s.adapter.processor(images=__import__("PIL.Image", fromlist=["Image"]).open(a).convert("RGB"), return_tensors="pt")["pixel_values"].contiguous()
    for _ in range(3): s.adapter.dag.predict_tensors({"pixels": px}, output_device="cpu")
    ms = []
    for _ in range(300):
        t = time.perf_counter(); s.adapter.dag.predict_tensors({"pixels": px}, output_device="cpu"); ms.append((time.perf_counter() - t) * 1000)
    ms.sort(); print("DAG median_ms", round(statistics.median(ms), 3), "p95", round(ms[284], 3), "fps", round(1000 / statistics.median(ms), 1))
