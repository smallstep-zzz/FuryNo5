"""Build and verify one real-shape ModernBERT padding/SDPA boundary."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch


def main(args):
    from furiosa.torch.config import get_cpu_fallback
    from furiosa.torch.profiler import Profiler
    from fxbx import ExecutionFXB
    from tplmachine.evidence import execution_plan_coverage
    from tplmachine.execution_plan import export_model

    def keep_mask(padding):
        batch, tokens = padding.shape
        batches = torch.arange(batch).view(batch, 1, 1, 1)
        rows = torch.arange(tokens).view(1, 1, tokens, 1)
        cols = torch.arange(tokens).view(1, 1, 1, tokens)
        guard = rows.ge(0)
        if args.window:
            guard = guard & (rows - cols).abs().le(args.window // 2)
        keep = padding.to(torch.bool)
        return (guard & keep[batches, cols]).expand(batch, 1, tokens, tokens)

    def key_bias(padding):
        hidden = ~padding.bool()
        return torch.zeros_like(hidden, dtype=torch.float32).masked_fill(hidden, float('-inf'))

    class Bias(torch.nn.Module):
        def forward(self, padding):
            if args.key_padding_bias:
                return key_bias(padding)
            return torch.where(keep_mask(padding), 0., float('-inf'))

    class Attention(torch.nn.Module):
        def forward(self, query, key, value, padding):
            batch, tokens, heads, depth = query.shape
            if args.key_padding_bias:
                q = query.squeeze(0).transpose(0, 1).unsqueeze(0)
                k, v = key, value
            else:
                q, k, v = (tensor.transpose(1, 2) for tensor in (query, key, value))
            if args.key_padding_bias == 'additive':
                mask = key_bias(padding)[:, None, None, :].expand(batch, heads, 1, tokens).contiguous()
            elif args.key_padding_bias == 'roundtrip':
                mask = key_bias(padding)[:, None, None, :] == 0
            else:
                mask = keep_mask(padding)
            result = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, mask, scale=0.125)
            return result.transpose(1, 2).reshape(batch, tokens, heads * depth).contiguous()

    args.output.mkdir(parents=True, exist_ok=args.run_only)
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(18)
    values = () if args.mask_only else tuple(
        torch.randn((1, args.tokens, args.heads, 64), generator=generator) for _ in range(3))
    if args.key_padding_bias and values:
        query, key, value = values
        values = (query, key.transpose(1, 2).contiguous(), value.transpose(1, 2).contiguous())
    full = torch.ones((1, args.tokens), dtype=torch.int32)
    partial = full.clone()
    partial[:, ::3] = 0
    masks = (full, partial, torch.zeros_like(full))
    model = (Bias() if args.mask_only else Attention()).eval()
    target = args.output / 'attention.fxb'
    elapsed = None
    if not args.run_only:
        started = perf_counter()
        export_model(model, (*values, partial), target, compile_workers=2,
                     artifact_root=args.artifact_root or args.output / 'artifacts')
        elapsed = perf_counter() - started
    plan = json.loads((target.with_suffix('.fxb.plan')/'execution-plan.json').read_text())
    prefix = 'replay' if args.run_only else 'case'
    cases = []
    with ExecutionFXB(target) as runner, torch.inference_mode():
        assert not get_cpu_fallback()
        for index, padding in enumerate(masks):
            reference = model(*values, padding)
            for attempt in range(3):
                trace = args.output / f'{prefix}-{index}-{attempt}.trace.json'
                started = perf_counter()
                with Profiler(str(trace)):
                    actual, = runner.predict((*values, padding))
                elapsed_call = perf_counter() - started
                events = json.loads(trace.read_text())['traceEvents']
                coverage = execution_plan_coverage(plan, events)
                cpu_routes = sum(e.get('name') == 'run_by_cpu' for e in events)
                diff = actual.ne(reference) if args.mask_only else ~torch.isclose(
                    actual, reference, atol=2e-6, rtol=3e-5)
                if cpu_routes or diff.any() or not coverage['unknown_graphs']:
                    break
            cases.append({'case': index, 'max_abs': None if args.mask_only else
                          float((actual - reference).abs().max()), 'outside': int(diff.sum()),
                          'zeros': int((actual == 0).sum()), 'shape': list(actual.shape),
                          'seconds': elapsed_call, 'coverage': coverage, 'cpu_routes': cpu_routes,
                          'trace_attempts': attempt + 1})
    summary = {'compile_s': elapsed, 'regions': len(plan['entries']['forward']['steps']), 'window': args.window,
               'input_shape': list((values or (full,))[0].shape), 'cases': cases}
    receipt = 'replay-summary.json' if args.run_only else 'summary.json'
    (args.output/receipt).write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)
    if any(row['outside'] or row['cpu_routes'] or row['coverage']['unknown_graphs'] for row in cases):
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tokens', type=int, required=True)
    parser.add_argument('--heads', type=int, required=True)
    parser.add_argument('--window', type=int)
    parser.add_argument('--mask-only', action='store_true')
    parser.add_argument('--key-padding-bias', choices=('additive', 'roundtrip'))
    parser.add_argument('--artifact-root', type=Path)
    parser.add_argument('--run-only', action='store_true')
    os.environ.setdefault('FURIOSA_TORCH_PROFILE', 'trace')
    os.environ['FXBX_TRACE_STEPS'] = '1'
    main(parser.parse_args())
