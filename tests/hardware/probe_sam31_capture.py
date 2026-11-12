"""Check the SAM 3.1 tracking image encoder's CPU capture and FXB admission."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch


def fixture(snapshot, frame):
    import numpy as np
    from PIL import Image, ImageOps
    from sam3.model.vitdet import Mlp
    from sam3.model_builder import _create_multiplex_tri_backbone

    backbone = _create_multiplex_tri_backbone(compile_mode=None, use_fa3=False, use_rope_real=True)
    checkpoint = torch.load(snapshot / 'sam3.1_multiplex.pt', map_location='cpu', weights_only=True, mmap=True)
    prefix = 'detector.backbone.vision_backbone.'
    weights = {k.removeprefix(prefix): v for k, v in checkpoint.get('model', checkpoint).items()
               if k.startswith(prefix)}
    missing, unexpected = backbone.load_state_dict(weights, strict=False)
    derived = {name for name, _ in backbone.named_buffers()
               if name.endswith(('.freqs_cis_real', '.freqs_cis_imag')) and name not in weights}
    if unexpected or set(missing) != derived or len(derived) != 64:
        raise ValueError('The official image encoder checkpoint and derived RoPE buffers disagree')
    del checkpoint, weights
    for name, buffer in backbone.named_buffers():
        if name in derived:
            parent, leaf = name.rsplit('.', 1)
            setattr(backbone.get_submodule(parent), leaf, buffer.contiguous())

    def match_weight_dtype(layer, args):
        value, = args
        return (value.to(dtype=layer.weight.dtype),)

    # The upstream fused fc1 returns BF16, while CPU fc2 requires its weight dtype.
    mlps = [module for module in backbone.modules() if isinstance(module, Mlp)]
    if not mlps:
        raise ValueError('The SAM 3.1 MLP structure changed')
    for module in mlps:
        module.fc2.register_forward_pre_hook(match_weight_dtype)

    class ImageEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone

        def forward(self, value):
            out = self.backbone(value, need_sam3_out=False, need_interactive_out=False,
                                need_propagation_out=True)
            return tuple(item.tensors for item in out[4])

    config = json.loads((snapshot / 'processor_config.json').read_text())
    config = config.get('image_processor', config)
    with Image.open(frame) as source:
        pixels = np.asarray(ImageOps.fit(source.convert('RGB'), (1008, 1008))).astype(np.float32) / 255
    mean = np.asarray(config.get('image_mean', [.5] * 3), dtype=np.float32)
    std = np.asarray(config.get('image_std', [.5] * 3), dtype=np.float32)
    example = torch.from_numpy(((pixels - mean) / std).transpose(2, 0, 1).copy())[None]
    return ImageEncoder().eval().requires_grad_(False), example


def main():
    from tplmachine.edf_export import EDFExportError, bind_exported
    from tplmachine.execution_plan import export_model
    from tplmachine.graph_capture import capture_for_export, canonicalize_channels_last_outputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('frame', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model, image = fixture(args.snapshot, args.frame)
    ep = capture_for_export(model, (image,), preserve_layer_norm=True)
    packed, layout = canonicalize_channels_last_outputs(ep)
    bind_exported(packed, (image,))
    captured = packed.module()
    cases = []
    with torch.no_grad():
        for value in (image, image.flip(-1).contiguous()):
            wanted, got = model(value), captured(value)
            assert len(wanted) == len(got) == 3
            results = []
            for reference, actual in zip(wanted, got):
                torch.testing.assert_close(actual, reference, atol=.02, rtol=.02)
                results.append({'shape': list(actual.shape), 'stride': list(actual.stride()),
                                'max_abs': (actual - reference).abs().max().item(),
                                'exact': torch.equal(actual, reference)})
            cases.append(results)
    report = {'revision': args.snapshot.name, 'input_counts': dict(Counter(
        spec.kind.name for spec in packed.graph_signature.input_specs)), 'output_layout': layout,
        'cpu_normalization': 'passed', 'cases': cases, 'compilation': 'not_run', 'npu_execution': 'not_run'}
    target = args.output / 'sam31.fxb'
    path = args.output / 'summary.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    try:
        export_model(ep, (image,), target, output_layout='contiguous', preserve_layer_norm=True,
                     source_metadata={'architecture': 'SAM3.1 tracking image encoder'}, preflight_only=True)
    except EDFExportError as error:
        report['preflight_error'] = error.code
    receipt = json.loads((args.output / 'sam31.fxb.plan' / 'preflight.json').read_text())
    report.update(preflight=receipt['status'], distinct_failure_groups=receipt.get('distinct_failure_groups', 0),
                  unresolved_nodes=sum(receipt.get('counts', {}).values()),
                  first_failures=receipt.get('first_failures', [])[:2])
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
