"""Replay an affine fixture on RNGD with a supplied CPU panel width."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch


def main(args):
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler, RecordFunction
    from fxbex.settings import npu_lock
    from tplmachine.pointwise_rules import compile_pointwise
    from tplmachine.research.ordered_affine import (
        compile_ordered_affine_fmas, load_ordered_affine_fmas, ordered_affine,
    )

    torch.set_num_threads(4)
    data = torch.load(args.fixture, weights_only=True, map_location='cpu')
    inputs = tuple(data[name].contiguous() for name in ('x', 'weight', 'bias'))
    x, weight, _ = inputs
    expected = torch.addmm(inputs[2], x, weight.T)
    if not torch.equal(expected, data['reference']):
        raise ValueError('fixture does not match the native FP32 affine')
    cpu = ordered_affine(*inputs, args.panel, lambda _, a, b, total: torch.addcmul(total, a, b))
    if not torch.equal(cpu.view(torch.int32), expected.view(torch.int32)):
        raise ValueError('native CPU affine does not match the supplied panel order')
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    paths = compile_ordered_affine_fmas(*x.shape, weight.shape[0], args.panel,
                                        artifact_root=args.output/'artifacts')
    shape = [x.shape[0], weight.shape[0]]
    cast = compile_pointwise([{'shape': shape, 'stride': [shape[1], 1], 'dtype': 'float32'}],
                             {'operation': 'cast', 'attributes': {'dtype': 'bfloat16'}},
                             artifact_root=args.output/'artifacts')
    build_s = perf_counter() - started
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    sdk.config.set_cpu_fallback(False)
    device = torch.device('furiosa:0')
    with npu_lock(), torch.inference_mode():
        fma = load_ordered_affine_fmas(paths, device)
        cast_kernel = sdk.Runnable(sdk.ir.Runnable.from_serialized_edf(
            Path(cast['edf_path']).read_bytes())).to(device)
        resident = tuple(value.to(device) for value in inputs)
        trace = args.output/'trace.json'
        started = perf_counter()
        with Profiler(str(trace)):
            with RecordFunction('ordered_affine::run', propagate=True):
                output = ordered_affine(*resident, args.panel, fma)
            with RecordFunction('ordered_affine::cast', propagate=True):
                narrowed, = cast_kernel(output)
            sdk.current_stream(device).synchronize()
        elapsed = perf_counter() - started
        actual, rounded = output.cpu(), narrowed.cpu()
    events = json.loads(trace.read_text())['traceEvents']
    marker = '::Task::ordered_affine::fma::'
    sites = {e['name'].split(marker, 1)[1] for e in events if marker in e.get('name', '')}
    remainder = x.shape[1] % args.panel
    report = {'shape': [list(x.shape), list(weight.shape)], 'panel': args.panel,
              'fp32_differences': int(actual.view(torch.int32).ne(expected.view(torch.int32)).sum()),
              'bf16_differences': int(rounded.view(torch.int16).ne(expected.bfloat16().view(torch.int16)).sum()),
              'max_abs': float((actual - expected).abs().max()), 'build_s': build_s,
              'run_s': elapsed, 'fma_sites': len(sites), 'expected_fma_sites': args.panel + remainder,
              'cast_task': any('::Task::ordered_affine::cast' in e.get('name', '') for e in events),
              'cpu_routes': sum(e.get('name') == 'run_by_cpu' for e in events)}
    (args.output/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    if (report['fp32_differences'] or report['bf16_differences'] or report['cpu_routes']
            or not report['cast_task'] or len(sites) != report['expected_fma_sites']):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--panel', type=int, required=True)
    os.environ['FURIOSA_TORCH_PROFILE'] = 'trace'
    main(parser.parse_args())
