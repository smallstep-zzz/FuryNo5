"""Record one non-streaming greedy chat endpoint per run, then compare saved runs."""
import argparse
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def post_chat(endpoint, payload, timeout):
    req = Request(endpoint.rstrip("/") + "/chat/completions",
                  data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def record(args, send=post_chat):
    prompts = json.loads(args.workload.read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
        raise ValueError("workload must be a nonempty JSON array of nonempty strings")

    def one(prompt_index):
        payload = {"model": args.model, "messages": [{"role": "user", "content": prompts[prompt_index]}],
                   "max_tokens": args.max_tokens, "temperature": 0, "stream": False}
        start = time.perf_counter()
        result = send(args.endpoint, payload, args.timeout)
        elapsed = time.perf_counter() - start
        message = result["choices"][0]["message"]
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty textual answer; check reasoning/parser settings or output budget")
        usage = result.get("usage") or {}
        metrics = (result.get("fxbex") or {}).get("metrics") or {}
        tokens = usage.get("completion_tokens", metrics.get("output_tokens"))
        inputs = usage.get("prompt_tokens", metrics.get("prompt_tokens"))
        if any(n is not None and (type(n) is not int or n < 0) for n in (tokens, inputs)):
            raise ValueError("invalid token count")
        return {"prompt_index": prompt_index, "e2e_s": elapsed,
                "answer_sha256": digest(content), "visible_chars": len(content),
                "completion_tokens": tokens, "prompt_tokens": inputs}

    for i in range(len(prompts)):
        one(i)
    indices = list(range(len(prompts))) * args.repeats
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        start = time.perf_counter()
        rows = list(pool.map(one, indices))
        wall = time.perf_counter() - start
    times = sorted(r["e2e_s"] for r in rows)
    counts = [r["completion_tokens"] for r in rows]
    return {"schema": 1, "model": args.model, "backend": args.label,
            "protocol": {"workload_sha256": digest(prompts), "comparison_id": args.comparison_id,
                         "concurrency": args.concurrency, "max_tokens": args.max_tokens,
                         "repeats": args.repeats, "warmup": len(prompts)},
            "requests": rows, "wall_s": wall, "requests_per_s": len(rows) / wall,
            "p50_ms": statistics.median(times) * 1000,
            "p95_ms": times[math.ceil(0.95 * len(times)) - 1] * 1000,
            "completion_tokens_per_s": None if None in counts else sum(counts) / wall}


def compare(left, right):
    if not (left["schema"] == right["schema"] == 1 and left["protocol"] == right["protocol"]):
        raise ValueError("run protocols differ")
    a, b = left["requests"], right["requests"]
    if not a or [r["prompt_index"] for r in a] != [r["prompt_index"] for r in b]:
        raise ValueError("incompatible request ordering or count")
    equal = sum(x["answer_sha256"] == y["answer_sha256"] for x, y in zip(a, b))
    lengths = [x["prompt_tokens"] == y["prompt_tokens"] for x, y in zip(a, b)
               if x["prompt_tokens"] is not None and y["prompt_tokens"] is not None]
    return {"baseline": left["backend"], "candidate": right["backend"],
            "identical_visible_answers": equal, "total_requests": len(a),
            "prompt_lengths_compared": len(lengths), "prompt_length_mismatches": lengths.count(False),
            "p50_ms": [left["p50_ms"], right["p50_ms"]],
            "p95_ms": [left["p95_ms"], right["p95_ms"]],
            "requests_per_s": [left["requests_per_s"], right["requests_per_s"]],
            "completion_tokens_per_s": [left["completion_tokens_per_s"], right["completion_tokens_per_s"]]}


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("record")
    p.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--comparison-id", required=True, help="matching checkpoint/tokenizer/template/device/SDK profile label")
    p.add_argument("--workload", type=Path, default=Path(__file__).with_name("workload.json"))
    p.add_argument("--concurrency", type=positive, default=1)
    p.add_argument("--max-tokens", type=positive, default=64)
    p.add_argument("--timeout", type=positive, default=180)
    p.add_argument("--repeats", type=positive, default=5)
    p.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("baseline", type=Path)
    c.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.cmd == "compare":
        result = compare(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    else:
        if args.out.exists():
            parser.error("report already exists")
        result = record(args)
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2, ensure_ascii=False)
        result = {k: v for k, v in result.items() if k != "requests"}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
