"""Small native FXB correctness cases for common Core ATen repairs."""
import argparse
import torch

from feature_acceptance import run_cases


class View(torch.nn.Module):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def forward(self, x):
        if self.operation == 'expand':
            return x.expand(2, 5, 8)
        if self.operation == 'select':
            return x.select(-1, 2)
        if self.operation == 'slice':
            return x[:, :, 1::3]
        if self.operation == 'squeeze':
            return torch.ops.aten.squeeze.dims(x, [1, -2]).relu()
        return x.permute(2, 0, 1)


class CompareMask(torch.nn.Module):
    def forward(self, values, left):
        return values.masked_fill((left <= -0.) | (left >= 2.), -13.)

class Lookup(torch.nn.Module):
    def __init__(self, op, dtype):
        super().__init__()
        self.op = op
        self.table = torch.nn.Parameter(torch.randn(16, 8, dtype=dtype), requires_grad=False)

    def forward(self, ids):
        indices = ids.to(torch.int64)
        if self.op == 'embedding':
            return torch.ops.aten.embedding.default(self.table, indices)
        return torch.index_select(self.table, 0, indices)

class EvalBatchNorm(torch.nn.Module):
    def __init__(self, legacy):
        super().__init__()
        self.legacy = legacy

    def forward(self, x, weight, bias, mean, variance):
        args = (x, weight, bias, mean, variance)
        if self.legacy:
            return torch.ops.aten._native_batch_norm_legit.default(*args, False, .1, 1e-5)[0]
        return torch.ops.aten._native_batch_norm_legit_no_training.default(*args, .1, 1e-5)[0]

class EvalDropout(torch.nn.Module):
    def forward(self, x):
        return torch.ops.aten.native_dropout.default(x, .75, False)[0].relu()


def cases(family):
    tol = {'atol': 0, 'rtol': 0}
    if family == 'layout':
        for op, shape, dtype in (
            ('expand', (2, 1, 8), torch.float32),
            ('select', (2, 5, 8), torch.bfloat16),
            ('slice', (1, 16, 32), torch.float32),
            ('permute', (2, 4, 8), torch.bfloat16),
            ('squeeze', (2, 1, 3, 1, 8), torch.bfloat16),
        ):
            yield {'name': op, 'model': View(op), 'inputs': (torch.randn(shape, dtype=dtype),),
                   'tolerance': tol, 'export_options': {'output_layout': 'contiguous', 'region_fusion': 'off'}}
        return
    if family == 'lookup':
        for op in ('embedding', 'index_select'):
            for dtype in (torch.float32, torch.bfloat16):
                ids = torch.tensor([0, 7, 15, 0], dtype=torch.int32)
                yield {'name': f'{op}-{dtype}'.replace('torch.', ''), 'model': Lookup(op, dtype),
                       'inputs': (ids,), 'tolerance': tol,
                       'variants': [((ids + i) % 16,) for i in range(5)],
                       'invalid_inputs': [(torch.full_like(ids, value),) for value in (-1, 16, 2**31 - 1)],
                       'export_options': {'region_fusion': 'off'}}
        return
    if family == 'norm':
        for rank in (2, 3, 4):
            dtype = torch.float32 if rank % 2 == 0 else torch.bfloat16
            x = torch.randn((2, 4, *([4] * (rank - 2))), dtype=dtype)
            vectors = tuple(torch.tensor(v, dtype=dtype) for v in (
                [.625, -1.25, 2., .75], [.5, -.125, 1., .25],
                [.5, -.25, 1., .125], [.5, 2., 1.25, 3.],
            ))
            yield {'name': f'eval-rank-{rank}', 'model': EvalBatchNorm(rank in (2, 4)),
                   'inputs': (x, *vectors), 'variants': [(x + i * .125, *vectors) for i in range(5)],
                   'tolerance': {'atol': 2e-6, 'rtol': 1 / 128 if dtype == torch.bfloat16 else 2e-6},
                   'export_options': {'region_fusion': 'off'}}
        return
    if family == 'dropout':
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn((2, 4, 8), dtype=dtype)
            yield {'name': str(dtype).removeprefix('torch.'), 'model': EvalDropout(), 'inputs': (x,),
                   'tolerance': tol, 'export_options': {'region_fusion': 'off'}}
        return
    for dtype in (torch.float32, torch.bfloat16):
        values = torch.arange(40, dtype=dtype).reshape(5, 8)
        left = torch.tensor([float('nan'), -float('inf'), -0., 2., float('inf')], dtype=dtype).reshape(5, 1)
        variants = [(values + i, left.roll(i, 0)) for i in range(5)]
        yield {'name': str(dtype).removeprefix('torch.'), 'model': CompareMask(), 'inputs': variants[0],
               'tolerance': tol, 'variants': variants, 'export_options': {'region_fusion': 'off'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=('layout', 'mask', 'lookup', 'norm', 'dropout'), required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.manual_seed(47)
    rows = run_cases(list(cases(args.family)), args.out, compile_workers=1)
    return 0 if all(row['status'] == 'passed' for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
