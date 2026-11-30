"""BF16 MaxPool2d on the NPU: bit-exact against torch, and fast.

The decoded bit pattern used to be narrowed by slicing the low half out of a bf16[...,2] view of each i32. That
cost 3.6 of the 4.1 ms of a [1,128,20,20] 5x5 pool (YOLO26n SPPF runs three of them); a typecast narrowing costs
nothing measurable. This probe guards both: outputs must match torch.max_pool2d bit for bit on random data and on
the IEEE edge domains the rule is built for (NaN, +-inf, +-0, subnormals), and a predict must stay under a bound.

usage: probe_pool_decode.py WORKDIR [--build-only] [--bound-ms 1.5]
Compile with --build-only on the CPU first (no NPU lease), then run without it under the NPU lease.
"""
import argparse, json, statistics as st, sys, time
from pathlib import Path
import torch

parser = argparse.ArgumentParser()
parser.add_argument('work', type=Path)
parser.add_argument('--build-only', action='store_true')
parser.add_argument('--bound-ms', type=float, default=1.5)
parser.add_argument('--iterations', type=int, default=100)
args = parser.parse_args()
args.work.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import furiosa.torch as sdk
from fxbx import ExecutionFXB
from tplmachine.execution_plan import export_model

# YOLO SPPF (5x5, stride 1, pad 2) at its real size and at another. The 3x3 stride-2 geometry is not covered: torch exports
# it as the indices variant (aten.max_pool2d_with_indices), which does not reach this value-only rule.
CASES = [('sppf_5x5_s1', (1, 128, 20, 20), 5, 1, 2), ('sppf_5x5_s1_small', (1, 32, 32, 32), 5, 1, 2)]


def module(kernel, stride, pad):
    class Pool(torch.nn.Module):
        def forward(self, x):
            # the value-only overload the rule consumes (F.max_pool2d may export the indices variant instead)
            return torch.ops.aten.max_pool2d.default(x, [kernel, kernel], [stride, stride], [pad, pad])
    return Pool().eval()


def inputs(shape):
    g = torch.Generator().manual_seed(7)
    yield 'random', torch.randn(shape, generator=g).bfloat16()
    yield 'all_negative', -torch.rand(shape, generator=g).bfloat16() - .01
    flat = torch.randn(shape, generator=g).bfloat16().view(-1)
    special = torch.tensor([float('nan'), float('inf'), -float('inf'), 0., -0., 2. ** -133, -(2. ** -133), 1e-38, 3.4e38],
                           dtype=torch.bfloat16)
    index = torch.randperm(flat.numel(), generator=g)[:flat.numel() // 4]
    flat[index] = special[torch.randint(len(special), (len(index),), generator=g)]
    yield 'ieee_edges', flat.view(shape)
    zeros = torch.zeros(shape).bfloat16()
    zeros.view(-1)[::3] = -0.
    yield 'signed_zeros', zeros


def same(a, b):
    # a NaN may carry any payload; everything else must match bit for bit
    return bool(((a.view(torch.int16) == b.view(torch.int16)) | (a.isnan() & b.isnan())).all())


packages = {}
for name, shape, kernel, stride, pad in CASES:
    out = args.work / f'{name}.fxbx'
    if not out.exists():
        export_model(module(kernel, stride, pad), (torch.randn(shape).bfloat16(),), out,
                     source_metadata={'architecture': 'Pool-' + name}, compile_workers=1, output_layout='contiguous',
                     artifact_root=args.work / 'cache' / name)
    packages[name] = out
if args.build_only:
    print('built', sorted(packages))
    sys.exit(0)
dev = torch.device('furiosa:0')
report = dict(cases={}, bound_ms=args.bound_ms)
for name, shape, kernel, stride, pad in CASES:
    row = dict(shape=list(shape), bit_exact={})
    with ExecutionFXB(packages[name]) as model, torch.no_grad():
        for label, x in inputs(shape):
            y = model.predict((x,))
            y = (y[0] if isinstance(y, (tuple, list)) else y).cpu()
            row['bit_exact'][label] = same(y, torch.nn.functional.max_pool2d(x, kernel, stride, pad))
        x = torch.randn(shape).bfloat16()
        times = []
        for i in range(args.iterations + 10):
            t = time.perf_counter(); model.predict((x,)); sdk.current_stream(dev).synchronize()
            if i >= 10:
                times.append(time.perf_counter() - t)
    row['predict_ms_p50'] = round(st.median(times) * 1e3, 3)
    row['ok'] = all(row['bit_exact'].values()) and row['predict_ms_p50'] < args.bound_ms
    report['cases'][name] = row
report['ok'] = all(r['ok'] for r in report['cases'].values())
(args.work / 'result.json').write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
sys.exit(0 if report['ok'] else 1)
