"""Isolate Wan's final FFN projection and gated residual in two public SDK stages."""

import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter

import torch


PREFIX = 'blocks.29.ffn.net.2'
K, N = 14336, 3072
INPUT_SHAPE = (2, 4, 4, K)
OUTPUT_SHAPE = (2, 4, 4, N)
ROWS = 32


class Projection(torch.nn.Module):
    def forward(self, x, rhs, bias):
        return torch.mm(x.reshape(ROWS, K), rhs) + bias.float()


class GatedResidual(torch.nn.Module):
    def forward(self, affine, hidden, gate):
        # The original FFN returns BF16 before transformer_wan.py promotes it.
        ff_output = affine.reshape(OUTPUT_SHAPE).bfloat16()
        return (hidden.float() + ff_output.float() * gate).bfloat16()


def load_weights(snapshot):
    from safetensors import safe_open

    directory = snapshot / 'transformer'
    index = json.loads((directory / 'diffusion_pytorch_model.safetensors.index.json').read_text())
    values = []
    for field in ('weight', 'bias'):
        key = f'{PREFIX}.{field}'
        shard = directory / index['weight_map'][key]
        with safe_open(str(shard), framework='pt', device='cpu') as handle:
            values.append(handle.get_tensor(key).bfloat16())
    return tuple(values)


def fixture(snapshot):
    rng = torch.Generator().manual_seed(29)
    if snapshot is None:
        weight = torch.zeros((N, K), dtype=torch.bfloat16)
        weight[0, 0] = 1.
        weight[1:, :16] = torch.randint(-4, 5, (N - 1, 16), generator=rng).bfloat16() / 16
        bias = torch.zeros(N, dtype=torch.bfloat16)
        bias[0] = 1.
        x = torch.zeros(INPUT_SHAPE, dtype=torch.float32)
        x[..., :16] = torch.randint(-4, 5, (*INPUT_SHAPE[:-1], 16), generator=rng).float() / 16
        x[..., 0] = 2**-8
    else:
        weight, bias = load_weights(snapshot)
        x = torch.randn(INPUT_SHAPE, dtype=torch.bfloat16, generator=rng).float()
    if (weight.shape, bias.shape) != ((N, K), (N,)):
        raise ValueError('Checkpoint projection must have weight [3072,14336] and bias [3072]')
    hidden = torch.randn(OUTPUT_SHAPE, dtype=torch.bfloat16, generator=rng)
    gate = torch.randn((N,), dtype=torch.float32, generator=rng)
    if snapshot is None:
        hidden[..., 0] = -1.
        gate[0] = 1.
    rhs = weight.t().contiguous().float()
    return weight, (x, rhs, bias, hidden, gate)


def tensor_spec(value):
    return {'shape': list(value.shape), 'stride': list(value.stride()),
            'dtype': str(value.dtype)}


def compare(actual, expected, *, atol=0., rtol=0.):
    if tensor_spec(actual) != tensor_spec(expected):
        raise ValueError(f'Tensor contract differs: {tensor_spec(actual)} vs {tensor_spec(expected)}')
    if not (torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        raise ValueError('Nonfinite projection or residual')
    bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
    error = (actual.float() - expected.float()).abs()
    return {'bit_differences': int((actual.view(bits) != expected.view(bits)).sum()),
            'outside_tolerance': int((error > atol + rtol * expected.float().abs()).sum()),
            'max_abs': float(error.max())}


def references(weight, inputs):
    x, rhs, bias, hidden, gate = inputs
    affine = Projection()(x, rhs, bias)
    split = GatedResidual()(affine, hidden, gate)
    ff_output = torch.nn.functional.linear(x.bfloat16(), weight, bias)
    native = (hidden.float() + ff_output.float() * gate).type_as(hidden)
    return affine, split, native


def stages(inputs, affine):
    x, rhs, bias, hidden, gate = inputs
    return (
        ('projection', Projection(), (x, rhs, bias)),
        ('gated_residual', GatedResidual(), (affine, hidden, gate)),
    )


def sdk_config():
    import furiosa.torch as sdk

    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    sdk.config.set_cpu_fallback(False)
    if sdk.config.get_cpu_fallback():
        raise RuntimeError('CPU fallback could not be disabled')
    return sdk


def compile_stages(out, inputs, affine, report):
    from tplmachine.export import normalize_metadata_assertions

    sdk = sdk_config()
    config = sdk.config.CompilerConfig(
        tactic_hint=sdk.config.TacticHintConfig.ForVisionModel,
        implicit_type_casting=False,
    )
    report['compiler'] = {'fusion': 8, 'mesh': 'single', 'implicit_type_casting': False,
                          'tactic_hint': 'ForVisionModel'}
    records = report['compiled'] = {}
    for name, model, args in stages(inputs, affine):
        report['stage'] = f'compile:{name}'
        ep = torch.export.export(model, args, strict=False).run_decompositions({})
        normalize_metadata_assertions(ep)
        (out / f'{name}.graph.txt').write_text(str(ep.graph) + '\n')
        start = perf_counter()
        runnable = sdk.compiler.compile(ep, config, task_name=f'wan29_{name}')
        if runnable.expected_num_fusion != 8:
            raise ValueError(f'{name} Runnable requires fusion {runnable.expected_num_fusion}')
        if len(runnable.input_dram_shapes) != len(args) or len(runnable.output_dram_shapes) != 1:
            raise ValueError(f'{name} Runnable has an unexpected input/output ABI')
        raw = bytes(runnable.serialize())
        (out / f'{name}.runnable').write_bytes(raw)
        records[name] = {'sha256': sha256(raw).hexdigest(), 'seconds': perf_counter() - start,
                         'input_dram_shapes': list(map(str, runnable.input_dram_shapes)),
                         'output_dram_shapes': list(map(str, runnable.output_dram_shapes))}


def run_stages(out, weight, inputs, prior, report):
    from furiosa.torch.profiler import Profiler

    sdk = sdk_config()
    device = torch.device('furiosa:0')
    stream = sdk.current_stream(device)
    x, rhs, bias, hidden, gate = inputs
    programs = {}
    for name, record in prior['compiled'].items():
        raw = (out / f'{name}.runnable').read_bytes()
        if sha256(raw).hexdigest() != record['sha256']:
            raise ValueError(f'{name} Runnable changed')
        compiled = sdk.ir.Runnable.deserialize(raw)
        if compiled.expected_num_fusion != 8:
            raise ValueError(f'{name} Runnable fusion changed')
        programs[name] = sdk.Runnable(compiled).to(device)

    resident_weight, resident_bias, resident_hidden = (v.to(device) for v in (rhs, bias, hidden))
    calls = report['calls'] = []
    for case, values in enumerate((inputs, (-x, rhs, bias, hidden, -gate))):
        affine, split, native = references(weight, values)
        left, _, _, _, scale = values
        args = (left.to(device), resident_weight, resident_bias)
        scale = scale.to(device)
        oracle_args = (affine.to(device), resident_hidden, scale)
        stream.synchronize()
        rows = {}
        calls.append(rows)
        outputs = []
        for name, expected in (('projection', affine), ('gated_residual', split), ('residual_only', split)):
            report['stage'] = f'run:{name}:{case}'
            trace = out / f'{name}-{case}.trace.json'
            started = perf_counter()
            runnable = programs['gated_residual' if name == 'residual_only' else name]
            with Profiler(str(trace)):
                result, = runnable(*(oracle_args if name == 'residual_only' else args))
                stream.synchronize()
            elapsed = perf_counter() - started
            if result.device != device:
                raise ValueError(f'{name} did not return a resident NPU tensor')
            if name == 'projection':
                args = (result, resident_hidden, scale)
            outputs.append((name, result, expected))
            events = json.loads(trace.read_text())['traceEvents']
            rows[name] = {
                'seconds': elapsed, 'trace': trace.name,
                'npu_tasks': sum('::Task' in e.get('name', '') for e in events),
                'cpu_routes': sum('run_by_cpu' in e.get('name', '') for e in events),
            }
        for name, result, expected in outputs:
            actual = result.cpu()
            rows[name].update(compare(actual, expected, **report['tolerance']))
            if name == 'gated_residual':
                rows[name]['native_reference'] = compare(actual, native, **report['tolerance'])
    report['passed'] = not sdk.config.get_cpu_fallback() and all(
        row['npu_tasks'] and not row['cpu_routes'] and not row['outside_tolerance']
        and not row.get('native_reference', {}).get('outside_tolerance', 0)
        for call in calls for name, row in call.items() if name != 'residual_only'
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('cpu', 'compile', 'run'), default='cpu')
    parser.add_argument('--snapshot', type=Path, help='cached Diffusers snapshot, for real FFN weight and bias')
    parser.add_argument('--out', type=Path, help='fresh compile directory, or existing directory for run')
    parser.add_argument('--atol', type=float, default=0.)
    parser.add_argument('--rtol', type=float, default=0.)
    args = parser.parse_args()
    if args.phase != 'cpu' and args.out is None:
        parser.error('--out is required for compile/run')
    if any(not isfinite(value) or value < 0 for value in (args.atol, args.rtol)):
        parser.error('tolerances must be finite and nonnegative')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    os.environ.setdefault('FURIOSA_TORCH_PROFILE', 'trace')
    start = perf_counter()
    weight, inputs = fixture(args.snapshot)
    affine, split, native = references(weight, inputs)
    tolerance = {'atol': args.atol, 'rtol': args.rtol}
    report = {'phase': args.phase, 'stage': 'cpu', 'torch': torch.__version__,
              'snapshot': str(args.snapshot.resolve()) if args.snapshot else None,
              'activations': 'synthetic', 'inputs': list(map(tensor_spec, inputs)),
              'affine': tensor_spec(affine), 'output': tensor_spec(split),
              'tolerance': tolerance, 'cpu_split_vs_native': compare(split, native, **tolerance),
              'cpu_seconds': perf_counter() - start}
    if args.snapshot is None:
        _, _, _, hidden, gate = inputs
        without_round = (hidden.float() + affine.reshape(OUTPUT_SHAPE) * gate).bfloat16()
        if (affine[0, 0].item(), split[0, 0, 0, 0].item(), without_round[0, 0, 0, 0].item()) != (
            1.00390625, 0., 0.00390625
        ) or report['cpu_split_vs_native']['bit_differences']:
            raise ValueError('Directed BF16 rounding check failed')
    if args.phase == 'cpu':
        print(json.dumps(report), flush=True)
        return 0
    if args.phase == 'compile':
        args.out.mkdir(parents=True, exist_ok=False)
    receipt = args.out / f'{args.phase}.json'
    try:
        if args.phase == 'compile':
            compile_stages(args.out, inputs, affine, report)
            report['npu_execution'] = 'untested'
        else:
            prior = json.loads((args.out / 'compile.json').read_text())
            if prior['stage'] != 'complete' or any(
                prior[field] != report[field] for field in ('snapshot', 'torch', 'inputs', 'affine', 'output')
            ):
                raise ValueError('Compiled stage fixture or ABI differs')
            run_stages(args.out, weight, inputs, prior, report)
        report['stage'] = 'complete'
    except Exception as error:
        report['error'] = {'type': type(error).__name__, 'message': str(error)[-3000:]}
        raise
    finally:
        receipt.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)
    return int(args.phase == 'run' and not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
