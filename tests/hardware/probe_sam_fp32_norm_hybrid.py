"""Validate ordered LayerNorm in a SAM encoder while other model ops run on CPU."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from probe_sam31_capture import fixture


@torch.inference_mode()
def main(snapshot, image, prepared, output):
    from fxbex.settings import npu_lock
    import furiosa.torch as sdk
    from furiosa.torch.profiler import Profiler, RecordFunction
    from tplmachine.research.ordered_layer_norm import OrderedLayerNorm

    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    model, frame = fixture(snapshot, image)
    layers = [(name, layer) for name, layer in model.backbone.trunk.named_modules()
              if isinstance(layer, torch.nn.LayerNorm) and tuple(layer.normalized_shape) == (1024,)]
    frames = (frame, frame.flip(-1).contiguous())
    references = tuple(model(value) for value in frames)
    sdk.set_fusion(8)
    sdk.set_mesh_kind(sdk.MeshKind.Single())
    sdk.config.set_cpu_fallback(False)
    rows, maps, cpu_routes, trace_calls = [], [], 0, set()
    with npu_lock():
        runner = OrderedLayerNorm(prepared)
        weights = {layer: (layer.weight.to(runner.device), layer.bias.to(runner.device)) for _, layer in layers}

        def capture(name):
            def hook(layer, inputs, cpu_reference):
                index = len(rows)
                x = inputs[0]
                with RecordFunction(f'sam_exact_norm::{index}', propagate=True):
                    started = perf_counter()
                    y = runner(x.contiguous().to(runner.device), *weights[layer], layer.eps).y.cpu()
                    seconds = perf_counter() - started
                mismatch = int((y.view(torch.int32) != cpu_reference.contiguous().view(torch.int32)).sum())
                rows.append({'name': name, 'seconds': seconds, 'fp32_bit_differences': mismatch,
                             'bf16_differences': int((y.bfloat16() != cpu_reference.bfloat16()).sum())})
                if index in (0, 1) or mismatch:
                    print(json.dumps(rows[-1]), flush=True)
                return y
            return hook

        hooks = [layer.register_forward_hook(capture(name)) for name, layer in layers]
        try:
            for index, (value, expected) in enumerate(zip(frames, references)):
                trace = output/f'frame-{index}.trace.json'
                with Profiler(str(trace)):
                    actual = model(value)
                events = json.loads(trace.read_text())['traceEvents']
                trace_calls.update(event['name'].split('sam_exact_norm::', 1)[1]
                                   for event in events if '::Task::sam_exact_norm::' in event.get('name', ''))
                cpu_routes += sum(event.get('name') == 'run_by_cpu' for event in events)
                summary = [
                    {'shape': list(want.shape), 'max_abs': float((got-want).abs().max()),
                     'outside': int((~torch.isclose(got,want,atol=.02,rtol=.02)).sum()),
                     'bit_exact': torch.equal(got,want)}
                    for got, want in zip(actual,expected)
                ]
                maps.append(summary)
                print(json.dumps({'frame':index,'calls':len(rows),'feature_maps':summary}),flush=True)
        finally:
            for hook in hooks:
                hook.remove()
    report = {'scope': 'only LayerNorm runs on NPU', 'calls':len(rows), 'confirmed_calls':len(trace_calls),
              'cpu_routes':cpu_routes, 'cpu_fallback_enabled':sdk.config.get_cpu_fallback(),
              'warm_median_s':median(row['seconds'] for row in rows[1:]),
              'counts':Counter(r['name'] for r in rows), 'feature_maps':maps, 'rows':rows}
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    if (cpu_routes or len(trace_calls)!=len(rows) or any(row['fp32_bit_differences'] for row in rows)
            or any(item['outside'] for frame in maps for item in frame)):
        raise SystemExit(1)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('snapshot','image','prepared','output'):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    os.environ.setdefault('FURIOSA_TORCH_PROFILE','trace')
    main(a.snapshot,a.image,a.prepared,a.output)
