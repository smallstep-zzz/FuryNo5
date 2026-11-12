"""Export and execute only the fixed-shape causal attention subgraph on RNGD."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter

import torch


class CausalAttention(torch.nn.Module):
    def forward(self, query, key, value):
        q, k, v = (tensor.transpose(1, 2) for tensor in (query, key, value))
        positions = torch.arange(query.shape[1])
        mask = positions[None, None, None, :] <= positions[None, None, :, None]
        mask = mask.expand(1, 1, query.shape[1], key.shape[1])
        output = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)
        return output.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)


def main():
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from fxbex.execution_fxb import ExecutionFXB, read_execution_plan
    from tplmachine.execution_plan import export_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--heads', type=int, default=12)
    parser.add_argument('--tokens', type=int, default=77)
    parser.add_argument('--head-width', type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    generator = torch.Generator().manual_seed(34)
    shape = (1, args.tokens, args.heads, args.head_width)
    cases = [tuple(torch.randn(shape, dtype=torch.bfloat16, generator=generator) for _ in range(3))
             for _ in range(3)]
    model = CausalAttention().eval()
    fxb = args.output / 'causal.fxb'
    build = export_model(model, cases[0], fxb, compile_workers=2)
    plan = read_execution_plan(fxb)
    steps = plan['entries']['forward']['steps']
    expected_steps = {
        f'execution_plan::forward::{i}::{step["kernel"]}'
        for i, step in enumerate(steps)
        if plan['kernels'][step['kernel']]['execution_kind'] == 'npu_compute'
    }
    os.environ.update(FXBX_TRACE_STEPS='1', FURIOSA_TORCH_PROFILE='trace')
    trace = args.output / 'trace.json'
    timings = []
    with Profiler(str(trace)), ExecutionFXB(fxb) as session:
        assert not get_cpu_fallback()
        for values in cases:
            reference = model(*values)
            start = perf_counter()
            actual, = session.predict(values)
            timings.append(perf_counter() - start)
            torch.testing.assert_close(actual, reference, atol=.005, rtol=.012)
    events = json.loads(trace.read_text())['traceEvents']
    tasks = Counter(event['name'].split('::Task::', 1)[1] for event in events
                    if '::Task::execution_plan::' in event.get('name', ''))
    cpu_routes = sum(event.get('name') == 'run_by_cpu' for event in events)
    assert expected_steps and all(tasks[key] >= len(cases) for key in expected_steps)
    assert not cpu_routes
    result = {'shape': shape, 'cases': len(cases), 'wall_s': timings, 'build': build['timings_s'],
              'npu_compute_steps': len(expected_steps), 'npu_tasks': sum(tasks.values()),
              'cpu_routes': cpu_routes, 'fxb': str(fxb)}
    (args.output / 'result.json').write_text(json.dumps(result) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
