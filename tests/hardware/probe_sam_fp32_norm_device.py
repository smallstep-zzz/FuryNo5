"""Bounded RNGD probe of the ordered FP32 LayerNorm and compensated FMA."""
import argparse
import json
import os
from pathlib import Path
import time

import torch


@torch.inference_mode()
def run(root, fixture, rows):
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler
    from fxbex.settings import npu_lock
    from tplmachine.sam_fp32_norm_reference import FMA_SITES, fp32_layer_norm_reference

    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    sdk.config.set_cpu_fallback(False)
    from tplmachine.research.ordered_layer_norm import OrderedLayerNorm
    d = torch.load(fixture, weights_only=True, map_location='cpu', mmap=True)
    width = d['weight'].numel()
    x = d['x'].reshape(-1, width)[:rows].contiguous()
    assert x.shape[0] == rows
    weight, bias = d['weight'], d['bias']
    expected = fp32_layer_norm_reference(x, weight, bias)
    native = torch.native_layer_norm(x, (width,), weight, bias, 1e-5)
    assert torch.equal(expected.y, native[0])
    with npu_lock():
        runner = OrderedLayerNorm(root, trace=True)
        values = tuple(value.to(runner.device) for value in (x, weight, bias))
        with Profiler(str(root/'trace.json')):
            started = time.perf_counter()
            actual = runner(*values)
            host = tuple(value.cpu() for value in actual)
            elapsed = time.perf_counter()-started
    errors = {name: int((actual.view(torch.int32) != wanted.view(torch.int32)).sum())
              for name, actual, wanted in zip(expected._fields, host, expected)}
    errors['bf16_output'] = int((host[0].bfloat16().view(torch.int16) != expected.y.bfloat16().view(torch.int16)).sum())
    events = json.loads((root/'trace.json').read_text())['traceEvents']
    tasks = [e['name'] for e in events if '::Task' in e.get('name', '')]
    observed = {name.split('ordered_ln::', 1)[1] for name in tasks if 'ordered_ln::' in name}
    cpu = sum(e.get('name') == 'run_by_cpu' for e in events)
    report = {'input_shape': list(x.shape), 'errors': errors, 'fma_calls': runner.counts, 'tasks': len(tasks),
              'missing_trace_stages': sorted(set(FMA_SITES+('rstd',))-observed),
              'cpu_routes': cpu, 'cpu_fallback_enabled': sdk.config.get_cpu_fallback(), 'wall_s_with_trace': elapsed}
    (root/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    if any(errors.values()) or report['missing_trace_stages'] or cpu or not tasks:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--rows', type=int, default=32)
    parser.add_argument('--width', type=int, default=1024)
    options = parser.parse_args()
    os.environ.setdefault('FURIOSA_TORCH_PROFILE', 'trace')
    torch.set_num_threads(3)
    if options.phase == 'prepare':
        from tplmachine.research.ordered_layer_norm import prepare_ordered_layer_norm
        prepare_ordered_layer_norm(options.output, options.rows, options.width)
    else:
        run(options.output, options.fixture, options.rows)
