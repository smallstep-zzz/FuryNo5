"""Build a demonstration FuryNo5 package for fxbx_decode.py.

This tiny deterministic recurrence exercises embedding, position inputs and
per-request state. It has no natural-language vocabulary or attention/KV
layers. Both entries consume exactly one token. Only --out invokes the SDK.

    python build_tiny_decoder.py --cpu-check
    python build_tiny_decoder.py --out /tmp/tiny-decoder
    python fxbx_decode.py /tmp/tiny-decoder/model.fxbx \
        --weights /tmp/tiny-decoder/weights.safetensors --ids 2 --new 4
"""
import argparse
from pathlib import Path
import shlex
import sys

import torch


VOCABULARY = 8
CONTEXT = 8


class TinyDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        basis = torch.eye(VOCABULARY, dtype=torch.bfloat16)
        self.token = torch.nn.Embedding.from_pretrained(basis.roll(1, dims=1), freeze=True)
        self.position = torch.nn.Embedding.from_pretrained(basis * 0.125, freeze=True)

    def forward(self, token_ids, positions, history):
        token = self.token(token_ids).reshape(1, VOCABULARY)
        pos = self.position(positions).reshape(1, VOCABULARY)
        scores = token + pos + history * 0.25
        return scores, scores


def inputs(token, position, history=None):
    return (torch.tensor([[token]], dtype=torch.int32),
            torch.tensor([[position]], dtype=torch.int32),
            history if history is not None else torch.zeros((1, VOCABULARY), dtype=torch.bfloat16))


@torch.no_grad()
def check_cpu(model):
    exported = torch.export.export(model, inputs(2, 0)).module()
    state, export_state = None, None
    token = 2
    observed = []
    for position in range(4):
        scores, state = model(*inputs(token, position, state))
        captured, export_state = exported(*inputs(token, position, export_state))
        torch.testing.assert_close(scores, captured, rtol=0, atol=0)
        torch.testing.assert_close(state, export_state, rtol=0, atol=0)
        if position == 1:
            reset_scores, _ = model(*inputs(token, position))
            if torch.equal(scores, reset_scores):
                raise ValueError("The toy's reference does not exercise persistent state")
        token = int(scores.argmax(-1).item())
        observed.append(token)
    if observed != [3, 4, 5, 6]:
        raise ValueError(f"Unexpected greedy tokens: {observed}")
    print("CPU eager and exported graphs agree; expected generated IDs:", observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-check", action="store_true")
    mode.add_argument("--out", type=Path, help="New output directory; requires the FuryNo5 build environment")
    args = parser.parse_args()
    model = TinyDecoder().eval()
    check_cpu(model)
    if args.cpu_check:
        return

    from safetensors.torch import save_file
    from tplmachine.fxb_export.model_export import build_program

    directory = args.out.absolute()
    directory.mkdir(parents=True, exist_ok=False)
    package = directory / "model.fxbx"
    weights = directory / "weights.safetensors"
    save_file(model.state_dict(), str(weights))
    entry = {"model": model, "example_inputs": inputs(2, 0), "state_inputs": {2: "request_history_slot"},
             "state_updates": {"request_history_slot": 1}, "user_output_indices": [0]}
    # Slot IDs must differ from graph tensor names. Both entries share the
    # weights, while the runtime allocates each request's state independently.
    build_program({"prefill": entry, "decode": entry}, package, concurrency=1,
                  source_metadata={"greedy_decode": {"schema": "fury.example.greedy.v1",
                                   "max_context": CONTEXT, "vocab_size": VOCABULARY}})
    command = [sys.executable, str(Path(__file__).resolve().with_name("fxbx_decode.py")),
               str(package), "--weights", str(weights), "--ids", "2", "--new", "4"]
    print("Run on a compatible NPU host:", shlex.join(command))


if __name__ == "__main__":
    main()
