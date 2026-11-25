"""Generate paired images with the same original scheduler/VAE and two NPU denoisers."""
from argparse import ArgumentParser
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch


def main():
    import furiosa.torch as ft
    from diffusers import Flux2KleinPipeline
    from fxbex.settings import delegate_npu_lock, lock_path
    from fxbx import ExecutionFXB
    from safetensors.torch import load_file

    cli = ArgumentParser(description=__doc__)
    for p in ('snapshot', 'principal_reference', 'baseline', 'candidate', 'output'):
        cli.add_argument(p, type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(6)
    ref = load_file(args.principal_reference)
    pipe = Flux2KleinPipeline.from_pretrained(args.snapshot, torch_dtype=torch.bfloat16,
                                             text_encoder=None, local_files_only=True)
    original = pipe.transformer.forward
    equal_outputs = {}
    times = {}
    ft.config.set_cpu_fallback(False)
    lease_path = lock_path()
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    with lease_path.open('a') as lease, torch.inference_mode():
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with delegate_npu_lock(lease.fileno()):
            for name in ('baseline', 'candidate'):
                with ExecutionFXB(getattr(args, name)) as runner:
                    steps, step_times = [], []

                    def run(*inputs, **kwargs):
                        assert not inputs
                        assert torch.equal(kwargs['img_ids'], ref['img_ids'])
                        assert torch.equal(kwargs['txt_ids'], ref['txt_ids'])
                        assert kwargs.get('guidance') is None
                        args = tuple(kwargs[key].contiguous() for key in
                                     ('hidden_states', 'encoder_hidden_states', 'timestep'))
                        start = perf_counter()
                        output = runner.predict(args)[0]
                        step_times.append(perf_counter() - start)
                        steps.append(output)
                        return (output,)

                    pipe.transformer.forward = run
                    try:
                        start = perf_counter()
                        image = pipe(prompt_embeds=ref['encoder_hidden_states'], height=512, width=512,
                                     num_inference_steps=4, max_sequence_length=128,
                                     generator=torch.Generator().manual_seed(20261122)).images[0]
                        elapsed = perf_counter() - start
                    finally:
                        pipe.transformer.forward = original
                    assert len(steps) == 4
                    image.save(args.output / f'{name}.png')
                    times[name] = {'wall_seconds': elapsed, 'denoiser_seconds': step_times,
                                   'image_pixels_sha256': sha256(image.tobytes()).hexdigest(),
                                   'size': list(image.size)}
                    equal_outputs[name] = steps
                    print(name, times[name], flush=True)
    result = {'stages': times, 'initial_seed': 20261122, 'checkpoint': args.snapshot.name,
              'scope': 'fixed prompt embeddings and seed; host scheduler and VAE; NPU denoiser',
              'same_denoiser_outputs': [torch.equal(a.view(torch.int16),b.view(torch.int16))
                                        for a,b in zip(equal_outputs['baseline'],equal_outputs['candidate'],strict=True)],
              'same_pixels': times['baseline']['image_pixels_sha256'] == times['candidate']['image_pixels_sha256']}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    assert result['same_pixels'] and all(result['same_denoiser_outputs'])


if __name__ == '__main__':
    main()
