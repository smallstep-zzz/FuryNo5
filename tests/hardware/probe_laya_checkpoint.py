"""Qualify the original decision and action outputs of a local Laya checkpoint."""

import argparse
import json
from pathlib import Path

import torch


class IntMaskInputs(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, attention, positions, keep, qtype):
        return self.model(ids, attention, positions, keep.bool(), qtype)


def capture_inputs(agent):
    keys = ('input_ids', 'attention_mask', 'marker_pos', 'marker_mask', 'qtype')
    captured = []

    def capture(_module, args, kwargs):
        captured.append(tuple(kwargs[k] for k in keys) if kwargs else args[:5])

    questions = {'action': {
        'type': 'choice', 'instructions': 'What should support do?',
        'criteria': {'refund': 'Refund the duplicate charge', 'ship': 'Track a delayed shipment',
                     'reset': 'Reset the password'},
    }}
    handle = agent.model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        agent.predict('A customer was charged twice for one invoice.', questions)
        agent.predict('A client was billed twice for one order.', questions)
    finally:
        handle.remove()
    if len(captured) != 2:
        raise ValueError('Expected exactly two decision model input tuples')
    return captured


def checked_int32(inputs):
    if any(not x.numel() or x.dtype not in (torch.bool, torch.int32, torch.int64)
           or x.min().item() < -(2**31) or x.max().item() >= 2**31 for x in inputs):
        raise ValueError('Expected nonempty integer or boolean inputs fitting int32')
    return tuple(x.int().contiguous() for x in inputs)


def main():
    import laya
    from tplmachine.execution_plan import export_model
    from tplmachine.verified_build import build_verified_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--artifact-root', type=Path)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.mha.set_fastpath_enabled(False)
    agent = laya.load(str(args.snapshot.resolve()), device='cpu', backend='eager')
    source = capture_inputs(agent)
    inputs, changed = map(checked_int32, source)
    model = IntMaskInputs(agent.model).eval().requires_grad_(False)
    with torch.no_grad():
        for original, narrowed in zip(source, (inputs, changed)):
            for actual, expected in zip(model(*narrowed), agent.model(*original), strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    if args.preflight_only:
        result = export_model(model, inputs, args.output, preflight_only=True, confidence_features=True)
        fields = ('status', 'regions', 'unique_kernels', 'confidence_feature_regions')
    else:
        if any(a.shape != b.shape for a, b in zip(inputs, changed, strict=True)):
            changed = (inputs[0].roll(1, -1), *inputs[1:])
        result = build_verified_model(
            model, inputs, args.output, validation_inputs=[changed], atol=.02, rtol=.02,
            repeats=2, confidence_features=True, compile_workers=4, artifact_root=args.artifact_root,
        )
        fields = ('status', 'output', 'fxb_sha256')
    print(json.dumps({key: result[key] for key in fields}))


if __name__ == '__main__':
    main()
