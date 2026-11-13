"""Probe FP32 singleton-height depthwise Conv2d through the public SDK."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F


TOLERANCE = {'atol': 2e-6, 'rtol': 3e-5}


class HorizontalDepthwise(torch.nn.Module):
    def __init__(self, candidate):
        super().__init__()
        self.candidate = candidate

    def forward(self, x, weight):
        channels, width = x.shape[1], x.shape[-1]
        taps = weight.shape[-1]
        pad = taps // 2
        if self.candidate == 'original':
            return F.conv2d(x, weight, padding=(0, pad), groups=channels)
        if self.candidate == 'transpose':
            vertical = F.conv2d(x.transpose(-2, -1), weight.transpose(-2, -1),
                                padding=(pad, 0), groups=channels)
            return vertical.squeeze(-1).unsqueeze(-2)
        values, kernel = x.squeeze(-2), weight.squeeze(-2)
        if self.candidate == 'conv1d':
            return F.conv1d(values, kernel, padding=pad, groups=channels).unsqueeze(-2)
        padded = F.pad(values, (pad, pad))
        coefficients = kernel.reshape(1, channels, taps)
        products = [padded[..., tap:tap + width] * coefficients[..., tap:tap + 1]
                    for tap in range(taps)]
        return torch.stack(products, dim=-1).sum(-1).unsqueeze(-2)


def compare(actual, expected):
    torch.testing.assert_close(actual, expected, **TOLERANCE)
    assert actual.is_contiguous(), 'expected dense NCHW output'
    return (actual - expected).abs().max().item()


def device_probe(args, ep, cases, report):
    import furiosa.torch as sdk
    from tplmachine.export import normalize_metadata_assertions
    from tplmachine.public_decompositions import inference_decompositions

    sdk.config.set_cpu_fallback(False)
    sdk.set_fusion(args.fusion)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    assert sdk.config.get_cpu_fallback() is False
    report.update(stage='compile', fusion=args.fusion, mesh='Single', cpu_fallback=False)
    start = perf_counter()
    ep = ep.run_decompositions(inference_decompositions())
    normalize_metadata_assertions(ep)
    (args.out / 'compiled-graph.txt').write_text(str(ep.graph) + '\n')
    code = sdk.compiler.compile(
        ep, sdk.config.CompilerConfig(implicit_type_casting=False),
        task_name=f'horizontal-depthwise-{args.candidate}')
    report.update(stage='compiled', compile_s=perf_counter() - start)
    if args.compile_only:
        return

    from tplmachine.research.npu_lease import npu_lease

    report.update(stage='runtime', device_cases=[])
    with npu_lease():
        run_cases(args.out, sdk, code, ep, cases, report['device_cases'])
    report['stage'] = 'device_passed'


def run_cases(out, sdk, code, ep, cases, rows):
    from furiosa.torch.export import ExportedProgramWeight
    from furiosa.torch.profiler import Profiler

    device = torch.device('furiosa:0')
    runnable = sdk.Runnable(code).to(device)
    binding = ExportedProgramWeight(ep)
    stream = sdk.current_stream(device)
    for index, (inputs, expected) in enumerate(cases):
        resident = tuple(t.to(device) for t in inputs)
        stream.synchronize()
        trace = out / f'case-{index}.trace.json'
        with Profiler(str(trace)):
            actual, = runnable(*binding.flatten_inputs(resident, {}))
            assert actual.device == device
            stream.synchronize()
        events = json.loads(trace.read_text())['traceEvents']
        task_names = [e['name'] for e in events if '::Task' in e.get('name', '')]
        cpu_routes = sum('run_by_cpu' in e.get('name', '') for e in events)
        row = {'trace': trace.name, 'npu_tasks': len(task_names),
               'task_names': sorted(set(task_names)), 'cpu_routes': cpu_routes}
        rows.append(row)
        row['max_abs_error'] = compare(actual.cpu(), expected)
        assert task_names and not cpu_routes and sdk.config.get_cpu_fallback() is False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', choices=('original', 'conv1d', 'transpose', 'tap_sum'),
                        default='conv1d')
    parser.add_argument('--fixture', type=Path, help='weights-only Torch dict with x, weight and optional alternate_x')
    parser.add_argument('--out', type=Path, help='compile and run under the shared device lease')
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--fusion', type=int, choices=(1, 2, 4, 8), default=8)
    args = parser.parse_args()
    if args.compile_only and args.out is None:
        parser.error('--compile-only requires --out')
    torch.set_num_threads(2)
    if args.fixture:
        fixture = torch.load(args.fixture, map_location='cpu', weights_only=True)
        x, weight = fixture['x'], fixture['weight']
        alternate = fixture.get('alternate_x', x.flip(-1))
    else:
        generator = torch.Generator().manual_seed(20261113)
        x = torch.randn((1, 120, 1, 40), generator=generator)
        alternate = torch.randn(x.shape, generator=generator)
        weight = torch.randn((120, 1, 1, 7), generator=generator)
    assert x.shape == alternate.shape == (1, 120, 1, 40)
    assert weight.shape == (120, 1, 1, 7)
    assert all(t.dtype == torch.float32 and t.is_contiguous() and torch.isfinite(t).all()
               for t in (x, alternate, weight))

    reference = HorizontalDepthwise('original')
    model = HorizontalDepthwise(args.candidate)
    cases = [((values, weight), reference(values, weight)) for values in (x, alternate)]
    ep = torch.export.export(model, (x, weight), strict=False).run_decompositions({})
    exported = ep.module()
    report = {'stage': 'cpu_passed', 'candidate': args.candidate, 'torch': torch.__version__,
              'fixture': str(args.fixture) if args.fixture else 'synthetic',
              'input_shape': list(x.shape), 'weight_shape': list(weight.shape),
              'tolerance': TOLERANCE,
              'cpu_max_abs_error': [compare(exported(*inputs), expected) for inputs, expected in cases]}
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / 'graph.txt').write_text(str(ep.graph) + '\n')
        os.environ.setdefault('FURIOSA_TORCH_PROFILE', 'trace')
        try:
            device_probe(args, ep, cases, report)
        except Exception as error:
            report['error'] = {'type': type(error).__name__, 'message': str(error)[-2000:]}
            raise
        finally:
            (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report), flush=True)
    else:
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
