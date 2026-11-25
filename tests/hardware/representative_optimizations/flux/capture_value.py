"""Capture the V-packing input using the original first FLUX.2 single attention."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch


class ProjectionCaptured(Exception):
    pass


def main():
    from diffusers.models.transformers import transformer_flux2
    from safetensors.torch import load_file, save_file

    cli = ArgumentParser(description=__doc__)
    cli.add_argument('snapshot', type=Path)
    cli.add_argument('reference', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(6)
    ref = load_file(args.reference)
    model = transformer_flux2.Flux2Transformer2DModel.from_pretrained(
        args.snapshot / 'transformer', torch_dtype=torch.bfloat16, local_files_only=True
    ).eval()
    captures = {}

    def capture(_layer, _args, output):
        assert tuple(output.shape) == (1, 1152, 27648)
        captures[f'step{i}'] = output[..., :9216].contiguous()
        raise ProjectionCaptured()

    hook = model.single_transformer_blocks[0].attn.to_qkv_mlp_proj.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            for i in (0, 3):
                try:
                    model(hidden_states=ref[f'hidden_states{i}'], encoder_hidden_states=ref['encoder_hidden_states'],
                          timestep=ref[f'timestep{i}'], img_ids=ref['img_ids'], txt_ids=ref['txt_ids'],
                          guidance=None, return_dict=False)
                except ProjectionCaptured:
                    assert f'step{i}' in captures
                    print(f'captured step{i}', flush=True)
                else:
                    raise RuntimeError('Expected actual first single-block projection')
    finally:
        hook.remove()
    save_file(captures, args.output)
    print(json.dumps({'checkpoint': args.snapshot.name, 'cases': list(captures), 'shape': [1,1152,9216]}), flush=True)


if __name__ == '__main__':
    main()
