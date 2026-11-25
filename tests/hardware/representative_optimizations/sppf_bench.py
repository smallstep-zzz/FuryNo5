"""Benchmark the shared YOLO11n/YOLO26n SPPF pool pyramid on Furiosa."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles
import time

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
import furiosa.torch as ft
from furiosa.torch.config import CompilerConfig
from furiosa.torch.profiler import Profiler


CHECKPOINTS = {
    "yolo11n": "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
    "yolo26n": "2e947b787d9e787b93a16772a5f55b1d4d8c4d86f53146149c5d6a642442d6f7",
}
POOL_ATTRS = {
    "kernel_shape": [5, 5], "pads": [2, 2, 2, 2],
    "strides": [1, 1], "dilations": [1, 1], "ceil_mode": 0,
}


def capture(model_file, model_digest, pixels):
    assert hashlib.sha256(model_file.read_bytes()).hexdigest() == model_digest
    model = onnx.load(model_file)
    pools = [node for node in model.graph.node
             if node.op_type == "MaxPool" and node.name.startswith("/model.9/")]
    concat = next(node for node in model.graph.node if node.name == "/model.9/Concat")
    assert len(pools) == 3
    source = pools[0].input[0]
    outputs = [p.output[0] for p in pools]
    assert [p.input[0] for p in pools] == [source, *outputs[:-1]]
    assert list(concat.input) == [source, *outputs]
    assert next(helper.get_attribute_value(a) for a in concat.attribute if a.name == "axis") == 1
    for step in pools:
        attrs = {"pads": [0] * 4, "strides": [1, 1], "dilations": [1, 1], "ceil_mode": 0}
        attrs.update({a.name: helper.get_attribute_value(a) for a in step.attribute})
        for key, value in POOL_ATTRS.items():
            assert attrs.get(key) == value
        assert attrs.get("auto_pad", b"NOTSET") == b"NOTSET"
    for name, shape in ((source, [1, 128, 20, 20]), (concat.output[0], [1, 512, 20, 20])):
        model.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    config.inter_op_num_threads = 1
    runtime = ort.InferenceSession(model.SerializeToString(), config, providers=["CPUExecutionProvider"])
    arrays = [runtime.run([source, concat.output[0]], {runtime.get_inputs()[0].name: x})
              for x in pixels]
    return source, [(torch.from_numpy(x.copy()), torch.from_numpy(y.copy())) for x, y in arrays]


def bitwise(actual, expected):
    assert actual.is_contiguous() and expected.is_contiguous()
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)


def reduce5(value, axis, pair_reuse):
    width = value.size(axis)
    start = value.narrow(axis, 0, 1)
    end = value.narrow(axis, width - 1, 1)
    padded = torch.cat((start, start, value, end, end), dim=axis)
    if pair_reuse:
        adjacent = torch.maximum(padded.narrow(axis, 0, width + 3).contiguous(),
                                 padded.narrow(axis, 1, width + 3).contiguous())
        group4 = torch.maximum(adjacent.narrow(axis, 0, width + 1).contiguous(),
                               adjacent.narrow(axis, 2, width + 1).contiguous())
        return torch.maximum(group4.narrow(axis, 0, width).contiguous(),
                             padded.narrow(axis, 4, width).contiguous())
    result = padded.narrow(axis, 0, width).contiguous()
    for offset in range(1, 5):
        result = torch.maximum(result, padded.narrow(axis, offset, width).contiguous())
    return result


class Pool(torch.nn.Module):
    def __init__(self, pair_reuse=False):
        super().__init__()
        self.pair_reuse = pair_reuse

    def forward(self, value):
        return reduce5(reduce5(value, -1, self.pair_reuse), -2, self.pair_reuse)


class Pyramid(torch.nn.Module):
    def __init__(self, pool):
        super().__init__()
        self.pool = pool

    def forward(self, value):
        one = self.pool(value)
        two = self.pool(one)
        three = self.pool(two)
        return torch.cat((value, one, two, three), dim=1)


def compile_one(module, value, label):
    start = time.perf_counter()
    exported = torch.export.export(module.eval(), (value,), strict=False)
    counts = {k: sum(k in str(n.target) for n in exported.graph.nodes)
              for k in ("aten.maximum", "aten.cat", "aten.max_pool2d")}
    cfg = CompilerConfig(implicit_type_casting=False, implicit_type_casting_all_activation=False)
    compiled = ft.CompileModule.from_exported(exported, compiler_config=cfg, task_name=label)
    elapsed = time.perf_counter() - start
    print("COMPILED", label, round(elapsed, 4), counts, flush=True)
    return compiled, {"compile_seconds": elapsed, "aten": counts}


def timed(fn, value, resident):
    start = time.perf_counter_ns()
    result = fn(value if resident else value.to("furiosa:0")).cpu()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    return result, elapsed


def trace(fn, value, label, path):
    with Profiler(str(path)):
        for _ in range(5):
            with torch.profiler.record_function(label):
                fn(value).cpu()
    events = json.loads(path.read_text())["traceEvents"]
    launches = [e for e in events if "::Task" in e.get("name", "")]
    runnable_calls = sum(e.get("name") == "Runnable::forward" for e in events)
    assert runnable_calls == (15 if label.endswith(("::separate", "::reuse_single")) else 5)
    cpu = [e for e in events if "run_by_cpu" in e.get("name", "")]
    transfers = [e for e in events if any(s in e.get("name", "") for s in
                                         ("::d2d", "DeviceToDevice", "device_to_device", "CopyD2D", "ConcatD2D"))]
    assert launches, "no official NPU tasks"
    assert not cpu, [e["name"] for e in cpu]
    return {"calls": 5, "runnable_calls": runnable_calls, "npu_tasks": len(launches),
            "cpu_fallback_events": len(cpu),
            "transfer_events": len(transfers), "task_names": sorted({e["name"] for e in launches})[:18],
            "trace_file": path.name}


def compare(compiled, fixtures, trace_root, calls):
    device = "furiosa:0"
    for mod in compiled.values():
        mod.to(device)
    strategies = {"separate": Pyramid(compiled["single_pool"])}
    for key, module in compiled.items():
        if key != "single_pool":
            strategies[key] = Pyramid(module) if key == "reuse_single" else module
    results = {}
    for model, (source, examples) in fixtures.items():
        results[model] = {"source_tensor": source, "input_shape": list(examples[0][0].shape),
                          "real_inputs": len(examples) - 1, "synthetic_inputs": 1, "strategies": {}}
        npu = [(x.to(device), y) for x, y in examples]
        for key, fn in strategies.items():
            for x, y in npu:
                bitwise(fn(x).cpu(), y)
            results[model]["strategies"][key] = {"bitwise_equal_all_inputs": True, "resident_ms": [],
                                                  "transfer_included_ms": []}
        for scope, resident in (("resident_ms", True), ("transfer_included_ms", False)):
            x = npu[0][0] if resident else examples[0][0]
            variants = list(strategies)
            for group in (variants, list(reversed(variants))):
                for _ in range(calls // 2):
                    for key in group:
                        result, elapsed = timed(strategies[key], x, resident)
                        bitwise(result, npu[0][1])
                        results[model]["strategies"][key][scope].append(elapsed)
        for key, fn in strategies.items():
            row = results[model]["strategies"][key]
            for scope in ("resident_ms", "transfer_included_ms"):
                samples = row[scope]
                row[f"{scope}_median"] = median(samples)
                row[f"{scope}_p95"] = quantiles(samples, n=20, method="inclusive")[18]
            row["trace"] = trace(fn, npu[0][0], f"yolo::{key}", trace_root / f"{model}-{key}-trace.json")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--calls", type=int, default=30)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--variant", choices=("fused", "reuse", "reuse_single"), action="append", default=None)
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(2)
    with Image.open("bus.jpg") as image:
        resized = ImageOps.pad(image.convert("RGB"), (640, 640), color=(114, 114, 114))
    pixels = [np.asarray(x).transpose(2, 0, 1)[None].astype(np.float32) / 255
              for x in (resized, ImageOps.mirror(resized))]
    fixtures = {name: capture(Path(f"{name}.onnx"), digest, pixels)
                for name, digest in CHECKPOINTS.items()}
    for name, (source, examples) in fixtures.items():
        control = torch.randn(examples[0][0].shape, generator=torch.Generator().manual_seed(403))
        examples.append((control, Pyramid(torch.nn.MaxPool2d(5, 1, 2))(control)))
        for x, y in examples:
            bitwise(Pyramid(Pool())(x), y)
            bitwise(Pyramid(Pool(True))(x), y)
        print("CPU bitwise", name, tuple(examples[0][0].shape), source, flush=True)
    if args.cpu_only:
        return

    ft.config.set_cpu_fallback(False)
    ft.set_fusion(8)
    ft.set_mesh_kind(ft.MeshKind.Single())
    first = next(iter(fixtures.values()))[1][0][0]
    variants = {"single_pool": Pool()}
    chosen = args.variant or ("fused", "reuse")
    if "fused" in chosen:
        variants["fused"] = Pyramid(Pool())
    if "reuse" in chosen:
        variants["reuse"] = Pyramid(Pool(True))
    if "reuse_single" in chosen:
        variants["reuse_single"] = Pool(True)
    compiled, receipts = {}, {}
    for key, module in variants.items():
        compiled[key], receipts[key] = compile_one(module, first, f"yolo_sppf_{key}")
    report = {"checkpoint_sha256": CHECKPOINTS, "torch": torch.__version__, "compile": receipts}
    lock = Path.home() / ".cache" / "fxbex" / "npu.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with torch.inference_mode():
            report["measurements"] = compare(compiled, fixtures, args.output, args.calls)
        compiled.clear()
        (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    for model, row in report["measurements"].items():
        print(model, {k: (round(v["resident_ms_median"], 5), round(v["transfer_included_ms_median"], 5),
                         v["trace"]["npu_tasks"]) for k, v in row["strategies"].items()}, flush=True)


if __name__ == "__main__":
    main()
