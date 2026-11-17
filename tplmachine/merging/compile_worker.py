"""Compile live steps [start, end) of a work directory as one Runnable and serialize it.

Usage: python -m tplmachine.merging.compile_worker WORKDIR START END OUTDIR
Exit 0: NNNNNN_NNNNNN.bin/.json written. Exit 2: the SDK rejected the group (one-line
JSON error on stdout). Exit 3: the compiled ABI differs from the plan. Other exits,
signals and timeouts say nothing about mergeability and are retried by the caller.
"""
import json
import operator
import re
import sys
import time
from pathlib import Path

from .plan import boundary, live_steps, load


def main(argv):
    root, start, end, out = argv[0], int(argv[1]), int(argv[2]), Path(argv[3])
    import torch
    import furiosa.torch as ft
    plan, sources = load(root)
    tensors = plan['tensors']
    group, inputs, outputs = boundary(plan, live_steps(plan), start, end)
    if not outputs:
        print(json.dumps({'error': 'group has no consumed outputs'}))
        return 2
    ft.config.set_cpu_fallback(False)
    ft.set_fusion(8)
    ft.set_mesh_kind(ft.MeshKind.Single())
    torch.set_num_threads(1)
    module, graph, modules = torch.nn.Module(), torch.fx.Graph(), {}
    env = {name: graph.placeholder(f'in_{i}') for i, name in enumerate(inputs)}
    for step in group:
        key = step['kernel']
        if key not in modules:
            modules[key] = f'k{len(modules)}'
            module.add_module(modules[key], ft.TclModule(sources[key]))
        call = graph.call_module(modules[key], tuple(env[i] for i in step['inputs']))
        for j, name in enumerate(step['outputs']):
            env[name] = graph.call_function(operator.getitem, (call, j))
    graph.output(tuple(env[o] for o in outputs))
    # Values do not matter for compilation; only shape, stride and dtype do.
    args = tuple(torch.empty_strided(tensors[n]['shape'], tensors[n]['stride'],
                                     dtype=getattr(torch, tensors[n]['dtype'])).zero_() for n in inputs)
    began = time.monotonic()
    try:
        with torch.no_grad():
            compiled = ft.CompileModule.from_module(torch.fx.GraphModule(module, graph), args, task_name=f'g{start}_{end}')
    except Exception as error:
        text = str(error)
        cause = re.search(r'Caused by:\s*\n\s*(.+)', text)
        print(json.dumps({'error': (cause.group(1) if cause else (text.strip().splitlines() or [type(error).__name__])[-1])[:300]}))
        return 2
    runnable = compiled.runnable._inner
    if ([list(s.host_sizes) for s in runnable.input_dram_shapes] != [tensors[n]['shape'] for n in inputs]
            or [list(s.host_sizes) for s in runnable.output_dram_shapes] != [tensors[n]['shape'] for n in outputs]
            or compiled.module_weight.weights):
        print(json.dumps({'error': 'compiled ABI differs from the plan'}))
        return 3
    name = f'{start:06d}_{end:06d}'
    (out / f'{name}.bin').write_bytes(runnable.serialize())
    (out / f'{name}.json').write_text(json.dumps({
        'start': start, 'end': end, 'kernels': len(group), 'inputs': inputs, 'outputs': outputs,
        'compile_s': round(time.monotonic() - began, 2), 'expected_num_fusion': runnable.expected_num_fusion}))
    print(json.dumps({'ok': name}))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
