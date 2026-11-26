"""Replace only the YOLO11n SPPF pool pyramid in the accepted replay bundle."""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
from fxbex.replay import replay
from furiosa.torch.profiler import Profiler, RecordFunction
from sppf_bench import Pool, Pyramid, bitwise, compile_one, timed


def fused_model(model, compiled):
    graph = deepcopy(model.graph)
    from yolo11_portable.fused_pool import ResidentMaxPool
    one, two, three = [node for node in graph.nodes
                      if node.op == "call_module" and isinstance(model.get_submodule(node.target), ResidentMaxPool)]
    x, = one.all_input_nodes
    assert two.all_input_nodes == [one] and three.all_input_nodes == [two]
    concat, = [node for node in three.users
               if node.all_input_nodes == [x, one, two, three]]
    assert set(one.users) == {two, concat}
    assert set(two.users) == {three, concat}
    assert set(three.users) == {concat}
    match = [str(node.target) for node in (one, two, three, concat)]
    assert all("model/9/" in target or "cat" in target for target in match), match
    rewritten = torch.fx.GraphModule(model, graph)
    rewritten.add_module("fused_sppf_pools", compiled)
    with graph.inserting_before(concat):
        result = graph.call_module("fused_sppf_pools", args=(x,))
    concat.replace_all_uses_with(result)
    for node in (concat, three, two, one):
        graph.erase_node(node)
    graph.lint()
    rewritten.recompile()
    return rewritten, match


def compare_traces(models, value, path):
    names = {key: [f"full-yolo/{key}/{index}" for index in range(5)] for key in models}
    with Profiler(str(path)):
        # An untimed call allows the SDK profiler to reestablish its time reference.
        models["baseline"](value).cpu()
        for index in range(5):
            for key, model in models.items():
                with RecordFunction(names[key][index], propagate=True):
                    model(value).cpu()
    events = json.loads(path.read_text())["traceEvents"]
    cpu = sum("run_by_cpu" in e.get("name", "") for e in events)
    assert not cpu
    spans = {event.get("name"): event for event in events if event.get("ph") == "X"}
    result = {}
    for key, labels in names.items():
        task_counts, runnable_counts = [], []
        for label in labels:
            span = spans[label]
            window_start, window_end = span["ts"], span["ts"] + span["dur"]
            window = [e for e in events if e.get("ph") == "X" and window_start <= e["ts"] < window_end]
            task_counts.append(sum("::Task" in e.get("name", "") for e in window))
            runnable_counts.append(sum(e.get("name") == "Runnable::forward" for e in window))
        assert all(task_counts) and all(runnable_counts)
        result[key] = {"calls": len(labels), "tasks_per_call": task_counts,
                       "runnable_calls_per_call": runnable_counts, "cpu_fallback_events": cpu}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    root = args.bundle_root.resolve()
    sys.path.insert(0, str(root / "python"))
    from yolo11_portable.adapter import YoloAdapter, configure, make_model, prepare_image

    YoloAdapter.preflight(root)
    index, = json.loads((root / "weights_index.json").read_text())["weights"]
    weights = root / index["path"]
    _, host = prepare_image(root / "bus.jpg")
    inputs = [torch.from_numpy(host), torch.from_numpy(np.flip(host, -1).copy())]
    ort_cfg = ort.SessionOptions()
    ort_cfg.intra_op_num_threads = 2
    ref = ort.InferenceSession(str(weights), ort_cfg, providers=["CPUExecutionProvider"])
    refs = [torch.from_numpy(ref.run(None, {ref.get_inputs()[0].name: x.numpy()})[0]) for x in inputs]
    configure()
    campaign = Path.home() / ".cache" / "fxbex"
    campaign.mkdir(parents=True, exist_ok=True)
    with (campaign / "npu.lock").open("a") as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pool, receipt = compile_one(Pyramid(Pool()), torch.zeros((1, 128, 20, 20)), "yolo_sppf_full_accepted")
        pool.to("furiosa:0")
        with replay(root) as stats:
            baseline = make_model(weights, root / "static_metadata.json")
            print("REPLAY_READY", flush=True)
            candidate, match = fused_model(baseline, pool)
            print("MATCH", match, flush=True)
            device_inputs = [x.to("furiosa:0") for x in inputs]
            refs_npu = [baseline(x).cpu() for x in device_inputs]
            for x, expected, cpu in zip(device_inputs, refs_npu, refs, strict=True):
                bitwise(candidate(x).cpu(), expected)
                torch.testing.assert_close(expected[:, :4], cpu[:, :4], rtol=0.001, atol=0.1)
                torch.testing.assert_close(expected[:, 4:], cpu[:, 4:], rtol=0.01, atol=0.002)
            stats_before = stats.compile_calls
            models = {"baseline": baseline, "candidate": candidate}
            measurements = {}
            for scope, resident in (("resident", True), ("transfer_included", False)):
                value = device_inputs[0] if resident else inputs[0]
                rows = {key: [] for key in models}
                for priority in (list(models), list(reversed(models))):
                    for _ in range(15):
                        for key in priority:
                            output, elapsed = timed(models[key], value, resident)
                            bitwise(output, refs_npu[0])
                            rows[key].append(elapsed)
                measurements[scope] = {key: {"median_ms": median(samples), "p95_ms": quantiles(samples, n=20, method="inclusive")[18],
                                              "samples_ms": samples} for key, samples in rows.items()}
            traces = compare_traces(models, device_inputs[0], args.output / "trace.json")
            assert not stats_before and not stats.compile_calls
            result = {"model": "giangndm/yolo11-onnx@8b180c762d5cf217886d16e64403508042207e4d",
                      "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                      "sppf_compile": receipt, "replaced_nodes": match, "bitwise_equal_all_outputs": True,
                      "tested_images": len(inputs), "cpu_reference_passed": True, "sdk_compile_calls_in_replay": stats.compile_calls,
                      "replay_hits": stats.replay_hits, "measurements": measurements, "traces": traces}
            (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            print({scope: {key: round(row["median_ms"], 4) for key, row in rows.items()}
                   for scope, rows in measurements.items()}, traces, flush=True)
            del models, baseline, candidate, device_inputs, pool


if __name__ == "__main__":
    main()
