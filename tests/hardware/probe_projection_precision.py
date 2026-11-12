"""Compare installed SDK affine operations with the native SAM projection fixtures."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torch.nn.functional import gelu


def bit_differences(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
    return int((actual.view(bits) != expected.view(bits)).sum())


def compare(actual, expected):
    delta = torch.where(actual.eq(expected), 0., (actual.float() - expected.float()).abs())
    return {
        'bit_differences': bit_differences(actual, expected),
        'bf16_bit_differences': bit_differences(actual.bfloat16(), expected.bfloat16()),
        'max_abs': float(delta.max()),
        'fp32_outside': int((~torch.isclose(actual.float(), expected.float(), atol=2e-6, rtol=3e-5)).sum()),
    }


def activation(bias, x, rhs):
    return torch.ops.aten._addmm_activation.default(bias, x, rhs, use_gelu=True)


def check_boundary():
    x = torch.tensor([[1., 2**-8]], dtype=torch.bfloat16)
    rhs = torch.ones((2, 2), dtype=torch.bfloat16)
    bias = torch.tensor([-1., 0.], dtype=torch.bfloat16)
    affine = torch.addmm(bias, x, rhs)
    expected = activation(bias, x, rhs)
    assert torch.equal(affine, torch.tensor([[2**-8, 1.]], dtype=torch.bfloat16))
    assert bit_differences(gelu(affine), expected) == 0
    assert bit_differences(gelu(x @ rhs + bias), expected) > 0
    assert bit_differences(gelu(torch.addmm(bias.float(), x.float(), rhs.float())).bfloat16(), expected) > 0


def load_fixture(path, kind):
    fixture = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    x, weight, bias = (fixture[name] for name in ('x', 'weight', 'bias'))
    n, dtype = (3072, torch.float32) if kind == 'qkv' else (4736, torch.bfloat16)
    assert all(t.dtype == dtype and t.is_contiguous() for t in (x, weight, bias))
    assert (x.shape, weight.shape, bias.shape) == ((8, 1024), (n, 1024), (n,))
    affine = torch.addmm(bias, x, weight.T)
    expected = affine if kind == 'qkv' else activation(bias, x, weight.T)
    assert bit_differences(expected, fixture['reference']) == 0, 'native reference changed'
    rhs = weight.T.contiguous()
    packed_affine = torch.addmm(bias, x, rhs)
    packed_output = packed_affine if kind == 'qkv' else activation(bias, x, rhs)
    assert bit_differences(packed_affine, affine) == bit_differences(packed_output, expected) == 0
    return (bias, x, rhs), affine, expected


def cpu_diagnostics(inputs, affine):
    bias, x, rhs = inputs
    xf, wf, bf = x.float(), rhs.float(), bias.float()
    xa = torch.cat((xf, xf.new_ones((xf.shape[0], 1))), dim=1)
    wa = torch.cat((wf, bf.unsqueeze(0)), dim=0)
    candidates = {
        'native_packed': torch.addmm(bias, x, rhs),
        'split_fp32': (xf @ wf + bf).to(affine.dtype),
        'augmented_k_fp32': (xa @ wa).to(affine.dtype),
        'fp64_reference': (x.double() @ rhs.double() + bias.double()).float().to(affine.dtype),
    }
    return {name: compare(candidate, affine) for name, candidate in candidates.items()}


def device_probe(out, kind, inputs, affine, expected, report, *, strict_aot, lookup_gelu):
    # Run this mode under the coordinator's exclusive device lock.
    import furiosa.torch as sdk
    from furiosa.torch import config
    from furiosa.torch.profiler import Profiler

    config.set_cpu_fallback(False)
    assert config.get_cpu_fallback() is False
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    device = torch.device('furiosa:0')
    stream = sdk.current_stream(device)
    stages = report['stages'] = {}
    report.update(fusion=8, mesh='Single', cpu_fallback_enabled=config.get_cpu_fallback())

    def operation(function):
        if not strict_aot:
            return lambda: function(*resident)
        from furiosa.torch.export import ExportedProgramWeight

        class Projection(torch.nn.Module):
            def forward(self, bias, left, right):
                return function(bias, left, right)

        ep = torch.export.export(Projection(), inputs, strict=False).run_decompositions({})
        started = perf_counter()
        code = sdk.compiler.compile(ep, config.CompilerConfig(implicit_type_casting=False))
        report.setdefault('compile_s', []).append(perf_counter() - started)
        runnable = sdk.Runnable(code).to(device)
        binding = ExportedProgramWeight(ep)
        return lambda: runnable(*binding.flatten_inputs(resident, {}))[0]

    def run(name, operation, reference):
        trace = out / f'{name}.trace.json'
        row = stages[name] = {'trace': str(trace)}
        start = perf_counter()
        with Profiler(str(trace)):
            result = operation()
            assert result.device == device and result.dtype == reference.dtype
            stream.synchronize()
        row['profiled_seconds'] = perf_counter() - start
        events = json.loads(trace.read_text())['traceEvents']
        row['npu_tasks'] = sum('::Task' in e.get('name', '') for e in events)
        row['cpu_routes'] = sum('run_by_cpu' in e.get('name', '') for e in events)
        row.update(compare(result.cpu(), reference))
        return result

    if lookup_gelu:
        from tplmachine.research.bf16_gelu_lookup import compile_bf16_gelu_lookup, load_bf16_gelu_lookup

        assert torch.equal(gelu(affine), expected)
        patterns = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
        cases = {'actual_mlp_gelu': affine, 'finite_bf16_gelu': patterns[torch.isfinite(patterns)]}
        for name, value in cases.items():
            started = perf_counter()
            contract = compile_bf16_gelu_lookup(value.numel(), artifact_root=out/'artifacts')
            report.setdefault('compile_s', []).append(perf_counter() - started)
            kernel = load_bf16_gelu_lookup(contract, device)
            activation_input = value.to(device)
            stream.synchronize()
            run(name, lambda: kernel(activation_input), gelu(value))
    else:
        resident = tuple(t.to(device) for t in inputs)
        stream.synchronize()
        result = run('addmm', operation(torch.addmm), affine)
        if kind == 'qkv':
            run('bf16_cast', result.bfloat16, affine.bfloat16())
        else:
            run('addmm_activation', operation(activation), expected)
    report['passed'] = config.get_cpu_fallback() is False and all(
        row['npu_tasks'] > 0 and row['cpu_routes'] == 0 and
        row['bf16_bit_differences'] == 0 and row['fp32_outside'] == 0
        for row in stages.values()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=('qkv', 'mlp'), default='qkv')
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--device-probe', action='store_true')
    parser.add_argument('--strict-aot', action='store_true')
    parser.add_argument('--lookup-gelu', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.device_probe and not (args.fixture and args.out):
        parser.error('--device-probe requires --fixture and --out')
    if args.lookup_gelu and (args.kind != 'mlp' or not args.device_probe or args.strict_aot):
        parser.error('--lookup-gelu requires --kind mlp --device-probe')

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    start = perf_counter()
    check_boundary()
    report = {'torch': torch.__version__, 'minimal_boundary': 'passed', 'kind': args.kind}
    if args.fixture:
        inputs, affine, expected = load_fixture(args.fixture, args.kind)
        report['fixture'] = str(args.fixture)
        report['inputs'] = [{'shape': list(t.shape), 'stride': list(t.stride()), 'dtype': str(t.dtype)}
                            for t in inputs]
        report['cpu_diagnostics'] = cpu_diagnostics(inputs, affine)
    report['cpu_seconds'] = perf_counter() - start

    if args.device_probe:
        os.environ['FURIOSA_TORCH_PROFILE'] = 'trace'
        args.out.mkdir(parents=True, exist_ok=False)
        report['passed'] = False
        try:
            device_probe(args.out, args.kind, inputs, affine, expected, report,
                         strict_aot=args.strict_aot, lookup_gelu=args.lookup_gelu)
        except Exception as exc:
            report['error'] = {'type': type(exc).__name__, 'message': str(exc)[-2000:]}
            raise
        finally:
            (args.out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report), flush=True)
        return 0 if report['passed'] else 1
    print(json.dumps(report), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
