"""Batch-one greedy decoding of a FuryNo5 named execution plan using fxbX.

Producer/consumer example contract (new metadata, not a vendor ABI):

    from tplmachine.fxb_export.model_export import build_program
    build_program(
        {"prefill": prefill_entry, "decode": decode_entry}, "decoder.fxbx",
        source_metadata={"greedy_decode": {
            "schema": "fury.example.greedy.v1", "vocab_size": V, "max_context": C
        }},
    )

Each entry's model takes (token_ids, absolute_positions, *state). Its public
inputs are ordered, contiguous int32 [1,S] (prefill) or [1,1] (decode).
Its only visible output is last-position *logits* [1,V]. Example entry spec
for a model that returns (last_logits, next_k, next_v):

    {"model": module, "example_inputs": (token_ids, positions, zero_k, zero_v),
     "state_inputs": {2: "request_k_slot", 3: "request_v_slot"},
     "state_updates": {"request_k_slot": 1, "request_v_slot": 2}, "user_output_indices": [0]}

K/V slots, or other recurrent slots, are functional and shared by both
entries. The producer must verify position semantics, vocabulary IDs, logits
and C against its original model. A consumer cannot infer them from shapes.
The initial prompt fills exactly S valid positions. Padding requires a
different contract. A pretrained LLM and matching tokenizer must be supplied
separately. Print token IDs from a compatible package:

    python fxbx_decode.py decoder.fxbx --ids 101 415 92 551 --new 4

For a future scheduler, keep one `with decoder.request(...) as tokens` scope
per request. Pull one token at a time; leaving the scope aborts or finishes it.
This example uses host greedy sampling and fixed per-request state. It does
not register a vLLM platform or implement paged KV, preemption or batching.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path


class GreedyDecoder:
    def __init__(self, session):
        self.session = session
        plan = session.plan
        contract = plan.get("source_metadata", {}).get("greedy_decode", {})
        if contract.get("schema") != "fury.example.greedy.v1":
            raise ValueError("Expected a producer-declared greedy_decode contract")
        self.max_context = contract["max_context"]
        self.vocab_size = contract["vocab_size"]
        for size in (self.max_context, self.vocab_size):
            if type(size) is not int or not 1 <= size <= 2**31:
                raise ValueError("max_context and vocab_size must fit int32 indices")

        states = {name for name, tensor in plan["tensors"].items() if tensor["kind"] == "state"}
        if not states:
            raise ValueError("Expected per-request state slots")
        for name in ("prefill", "decode"):
            entry = plan["entries"][name]
            if (len(entry["inputs"]) != 2 or len(entry["outputs"]) != 1
                    or set(entry["state_updates"]) != states):
                raise ValueError(f"{name} must take IDs and positions, return logits and update every state")
            token, pos = (plan["tensors"][key] for key in entry["inputs"])
            shape = token["shape"]
            if len(shape) != 2 or shape[0] != 1 or not 1 <= shape[1] <= self.max_context:
                raise ValueError(f"{name} token shape must be [1, S] within context")
            for spec in (token, pos):
                if (spec["kind"] != "user_input" or spec["dtype"].removeprefix("torch.") != "int32"
                        or spec["shape"] != shape or spec["stride"] != [shape[1], 1]):
                    raise ValueError(f"{name} requires two contiguous int32 tensors with identical shape")
            output = plan["tensors"][entry["outputs"][0]]
            if (output["shape"] != [1, self.vocab_size]
                    or output["dtype"].removeprefix("torch.") not in ("float32", "bfloat16", "float16")):
                raise ValueError(f"{name} must return floating last-token logits [1, vocab_size]")
            if name == "prefill":
                self.prompt_length = shape[1]
            elif shape[1] != 1:
                raise ValueError("decode must take one token")

    @contextmanager
    def request(self, prompt_ids, *, max_new_tokens, eos_ids=()):
        prompt = list(prompt_ids)
        stops = frozenset(eos_ids)
        if len(prompt) != self.prompt_length:
            raise ValueError(f"Expected exactly {self.prompt_length} prompt tokens")
        if any(type(n) is not int or not 0 <= n < self.vocab_size for n in (*prompt, *stops)):
            raise ValueError("Token ID outside declared vocabulary")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= self.max_context - len(prompt):
            raise ValueError("Invalid output token budget for this context")
        with self.session.new_state() as state:
            tokens = self._tokens(prompt, max_new_tokens, stops, state)
            try:
                yield tokens
            finally:
                tokens.close()

    def _tokens(self, prompt, limit, stops, state):
        import torch

        ids, positions = prompt, list(range(len(prompt)))
        for index in range(limit):
            inputs = tuple(torch.tensor([values], dtype=torch.int32) for values in (ids, positions))
            logits, = self.session.run("decode" if index else "prefill", inputs, state=state, output_device="cpu")
            if not torch.isfinite(logits).all().item():
                raise ValueError("Model returned non-finite logits")
            token = int(logits[0].argmax().item())
            yield token
            if token in stops:
                return
            ids, positions = [token], [len(prompt) + index]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("package", type=Path)
    parser.add_argument("--weights", type=Path, help="External .safetensors or indexed directory")
    parser.add_argument("--ids", nargs="+", type=int, required=True)
    parser.add_argument("--new", type=int, default=1)
    parser.add_argument("--eos-id", type=int, action="append", default=[])
    args = parser.parse_args()
    from fxbx import GraphFXB, SafeTensorWeights

    weights = SafeTensorWeights(args.weights) if args.weights else None
    with GraphFXB(args.package, weights=weights) as session:
        decoder = GreedyDecoder(session)
        with decoder.request(args.ids, max_new_tokens=args.new, eos_ids=args.eos_id) as tokens:
            print(list(tokens))


if __name__ == "__main__":
    main()
