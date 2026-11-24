"""Record real pre-RoPE Q and K using a retained FLUX.2 image-generation input."""
import argparse
from pathlib import Path
import json

import torch


class QKCaptured(Exception):
    pass


def main():
    from diffusers.models.transformers import transformer_flux2
    from safetensors.torch import load_file, save_file

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(6)
    ref = load_file(args.reference)
    model = transformer_flux2.Flux2Transformer2DModel.from_pretrained(
        args.snapshot / "transformer", torch_dtype=torch.bfloat16, local_files_only=True
    ).eval()
    captures = {}
    frequencies = {}

    def capture(x, cos_sin, *, sequence_dim, **options):
        assert sequence_dim == 1
        assert tuple(x.shape) == (1, 1152, 24, 128)
        item = len(captures)
        cos, sin = cos_sin
        for name, value in (('cos', cos), ('sin', sin)):
            value = value[None, :, None, :].contiguous()
            if name in frequencies:
                assert torch.equal(frequencies[name], value)
            else:
                frequencies[name] = value
        captures[f"step{item // 2}.{'q' if item % 2 == 0 else 'k'}"] = x.detach().contiguous().view(-1,128)
        if item % 2 == 1:
            raise QKCaptured()
        return original(x, cos_sin, sequence_dim=sequence_dim, **options)

    original = transformer_flux2.apply_rotary_emb
    transformer_flux2.apply_rotary_emb = capture
    try:
        with torch.inference_mode():
            for i in range(4):
                try:
                    model(
                        hidden_states=ref[f"hidden_states{i}"], encoder_hidden_states=ref["encoder_hidden_states"],
                        timestep=ref[f"timestep{i}"], img_ids=ref["img_ids"], txt_ids=ref["txt_ids"],
                        guidance=None, return_dict=False,
                    )
                except QKCaptured:
                    assert len(captures) == 2 * (i + 1)
                else:
                    raise RuntimeError("Did not observe first block's rotary inputs")
    finally:
        transformer_flux2.apply_rotary_emb = original
    save_file(captures | frequencies, args.output)
    print(json.dumps({"checkpoint": args.snapshot.name, "references": str(args.reference),
                      "cases": list(captures), "shape": [27648, 128]}), flush=True)


if __name__ == "__main__":
    main()
