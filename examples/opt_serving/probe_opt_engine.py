"""Check an Opt recipe's pinned Qwen checkpoint directly on the official engine."""
import argparse
import json
import math
import os
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

from fxbex.settings import npu_lock
from serve_recipe import launch_args


def write_json(path, value):
    path.with_suffix(".tmp").write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    path.with_suffix(".tmp").replace(path)


def generate(model, device, tokenizer, ids, limit, end_ids):
    import furiosa_opt_engine as engine

    spec = model.cache
    capacity = len(ids) + limit
    if capacity > model.window:
        raise ValueError(f"Prompt and output budget need {capacity} positions; window={model.window}")
    if not all(isinstance(group.kind, engine.decoder.Kind.Paged) for group in spec.groups):
        raise ValueError("The probe requires a paged decoder cache")
    rows = [list(range(math.ceil(capacity / spec.pools[group.pool].block)))
            for group in spec.groups]
    cache = engine.decoder.Cache(spec, max(map(len, rows)))
    out, times = [], []
    cached = 0
    start = time.perf_counter()
    while len(ids) - cached > model.rows:
        chunk = ids[cached:cached + model.rows]
        tokens = engine.HostTensor(chunk, dtype="int32").to_hbm(device)
        request = engine.decoder.Request(rows, cached, tokens, engine.decoder.Keep.NONE)
        model.forward([request], cache).wait()
        cached += len(chunk)
    current = ids[cached:]
    for _ in range(limit):
        tokens = engine.HostTensor(current, dtype="int32").to_hbm(device)
        request = engine.decoder.Request(rows, cached, tokens, engine.decoder.Keep.LAST)
        result = model.forward([request], cache).to_host().numpy()
        if result.shape != (1,) or result.dtype.name != "int32":
            raise ValueError(f"Expected a single greedy token, got {result.shape} {result.dtype}")
        token = int(result[0])
        times.append((time.perf_counter() - start) * 1000)
        if not 0 <= token < len(tokenizer):
            raise ValueError(f"Invalid generated token {token}")
        out.append(token)
        if token in end_ids:
            break
        cached += len(current)
        current = [token]
        start = time.perf_counter()
    return {"output_ids": out, "text": tokenizer.decode(out, skip_special_tokens=True),
            "eos_reached": out[-1] in end_ids, "synchronized_step_ms": times}


def main():
    import furiosa_opt_engine as engine
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--chip", required=True, type=int, help="Visible physical RNGD chip index")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    command = launch_args(args.package, 8000)
    name, rev = command[1], command[command.index("--revision") + 1]
    path = Path(snapshot_download(name, revision=rev, local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    config = json.loads((path / "generation_config.json").read_text())
    end = config["eos_token_id"]
    end_ids = set(end if isinstance(end, list) else [end])
    prompts = ["Reply with the sum of 7 and 5. /no_think",
               "Extract the order number only: Order F-028 has shipped. /no_think"]
    inputs = []
    for prompt in prompts:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False,
                                            return_dict=False)
        inputs.append({"prompt": prompt, "input_ids": list(ids)})
    write_json(args.out / "engine-prompts.json", inputs)
    checkpoint = engine.Checkpoint(path)
    options = engine.LoadOptions().chips(1)
    options.parse(checkpoint)
    report = {"route": "official-opt-engine-direct", "model": name, "revision": rev,
              "engine_version": version("furiosa-opt-engine"), "pid": os.getpid(),
              "chip": args.chip, "pe_range": [0, 8], "rows": []}
    with npu_lock():
        device = engine.Device(engine.Placement([args.chip], range(8)))
        report["available_before_bytes"] = device.available
        start = time.perf_counter()
        model = options.load(checkpoint, device)
        device.synchronize()
        report.update(load_s=time.perf_counter() - start, available_after_bytes=device.available,
                      class_name=type(model).__qualname__, model_size=model.size,
                      precision=model.precision, window=model.window, max_rows_per_call=model.rows)
        write_json(args.out / "engine-results.json", report)
        marker = subprocess.run(["furiosa-smi", "ps"], capture_output=True, text=True, timeout=15)
        (args.out / "engine-smi.txt").write_text(marker.stdout + marker.stderr)
        print("Loaded", name, model.size, model.precision, flush=True)
        for repeat in range(2):
            for item in inputs:
                row = generate(model, device, tokenizer, item["input_ids"], 20, end_ids)
                row.update(item, repeat=repeat)
                report["rows"].append(row)
                print(repeat, repr(row["text"]), flush=True)
                write_json(args.out / "engine-results.json", report)
        device.synchronize()


if __name__ == "__main__":
    main()
