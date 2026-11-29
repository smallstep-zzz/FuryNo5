"""Execution-plan A/B for the tcl_region Softmax/Norm vocabulary: region_fusion off vs partial.

Same model, inputs, CPU reference and SDK; reports plan steps, numerics and warm latency
(measure_pair: unprofiled, host transfer included, NPU trace coverage and no CPU fallback).
usage: compare_region_rows.py OUTPUT_DIR ARTIFACT_ROOT [CASE ...]
"""
import json
import sys
from pathlib import Path

import torch

from compare_aten_regions import measure_pair


class LayerNormLinear(torch.nn.Module):
    """Pre-norm projection: decomposed LayerNorm (row means, broadcasts, eps) then a BF16 linear."""
    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(384, eps=1e-6)
        self.proj = torch.nn.Linear(384, 384)

    def forward(self, x):
        return self.proj(self.norm(x))


class Attention(torch.nn.Module):
    """Model-written attention core: bmm -> scale -> softmax -> bmm (K given pre-transposed)."""
    def forward(self, q, k_t, v):
        return torch.bmm(torch.softmax(torch.bmm(q, k_t) * 0.125, -1), v)


def cases():
    g = torch.Generator().manual_seed(7)
    rnd = lambda *s: torch.randn(*s, generator=g).bfloat16()
    torch.manual_seed(7)
    return {'layer_norm_linear': (LayerNormLinear().eval().bfloat16().requires_grad_(False), (rnd(1, 145, 384),)),
            'attention_softmax': (Attention().eval(), (rnd(8, 145, 64), rnd(8, 64, 145), rnd(8, 145, 64)))}


def main():
    from tplmachine.execution_plan import export_model
    out, artifacts = Path(sys.argv[1]), Path(sys.argv[2])
    chosen = sys.argv[3:]
    torch.set_num_threads(4)
    for name, (model, inputs) in cases().items():
        if chosen and name not in chosen:
            continue
        root = out / name
        root.mkdir(parents=True, exist_ok=True)
        examples = [inputs, tuple(x.mul(-.5) for x in inputs)]
        with torch.no_grad():
            reference = [model(*case) for case in examples]
            reference = [r if isinstance(r, tuple) else (r,) for r in reference]
        report = {'case': name}
        import fxbx
        weights = dict(model.state_dict())

        class WithWeights(fxbx.ExecutionFXB.__mro__[0]):  # measure_pair opens packages without weights
            def __init__(self, path, **kw):
                super().__init__(path, weights=kw.pop('weights', weights) or None, **kw)
        fxbx.ExecutionFXB = WithWeights
        try:
            packages, build = {}, {}
            for policy in ('off', 'partial'):
                packages[policy] = root / f'{policy}.fxbx'
                build[policy] = export_model(model, inputs, packages[policy], artifact_root=artifacts,
                                             compile_workers=4, region_fusion=policy, region_compile_limit=16)
            report['build'] = {k: {'steps': v['execution_steps'], 'fusion': v.get('fusion')} for k, v in build.items()}
            if build['partial']['execution_steps'] >= build['off']['execution_steps']:
                report['status'] = 'no_fusion'
            else:
                report.update(measure_pair(packages, examples, reference, root, rtol=.05, atol=.05), status='measured')
        except Exception as exc:
            import traceback
            traceback.print_exc()
            report.update(status='failed', error=f'{type(exc).__name__}: {str(exc)[-600:]}')
        (root / 'result.json').write_text(json.dumps(report, indent=2, default=str))
        print('RESULT ' + json.dumps(report, default=str)[:3000], flush=True)


if __name__ == '__main__':
    main()
