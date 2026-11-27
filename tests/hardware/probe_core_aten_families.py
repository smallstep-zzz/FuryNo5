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

class TensorCompareMask(torch.nn.Module):
    def forward(self, values, left, right):
        return (values.masked_fill(left <= right, -11.),
                values.masked_fill(left < right, -12.),
                values.masked_fill(left >= right, -13.),
                values.masked_fill(left > right, -14.),
                values.masked_fill(left == right, -15.),
                values.masked_fill(left != right, -16.))

class Lookup(torch.nn.Module):
    def __init__(self, op, dtype):
        super().__init__()
        self.op = op
        self.table = torch.nn.Parameter(torch.randn(16, 8, dtype=dtype), requires_grad=False)

    def forward(self, ids):
        indices = ids.to(torch.int64)
        if self.op == 'embedding':
            return torch.ops.aten.embedding.default(self.table, indices)
        if self.op == 'index':
            return self.table[indices]
        return torch.index_select(self.table, 0, indices)

class Gather(torch.nn.Module):
    def __init__(self, dim, row=False):
        super().__init__()
        self.dim = dim
        self.row = row

    def forward(self, table, ids):
        indices = ids.to(torch.int64)
        if self.row:
            indices = indices.unsqueeze(-1).expand(-1, -1, table.shape[-1])
        return table.gather(self.dim, indices)

    def bit_reference(self, table, ids):
        word = torch.int32 if table.dtype == torch.float32 else torch.int16
        # Torch's BF16 gather can canonicalize NaNs; integer gather checks the source bits.
        return self(table.view(word).int(), ids).to(word)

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

class Int32Scan(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return x.cumsum(self.dim, dtype=torch.int32)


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
    if family == 'external-lookup':
        for op in ('embedding', 'index_select'):
            for dtype in (torch.float32, torch.bfloat16):
                ids = torch.tensor([0, 7, 15, 0], dtype=torch.int64)
                if op == 'embedding':
                    ids = ids.unsqueeze(0)
                yield {'name': f'{op}-{dtype}'.replace('torch.', ''), 'model': Lookup(op, dtype),
                       'inputs': (ids,), 'tolerance': tol,
                       'variants': [((ids + i) % 16,) for i in range(5)],
                       'invalid_inputs': [(torch.full_like(ids, value),) for value in
                                          (-1, 16, 2**32 + 1, -2**63, 2**63 - 1)],
                       'normal_replay': True,
                       'export_options': {'region_fusion': 'off'}}
        return
    if family == 'advanced-lookup':
        for dtype in (torch.float32, torch.bfloat16):
            ids = torch.tensor([-16, -1, 0, 15], dtype=torch.int64)
            variants = [(torch.where(ids < 0, (ids + i) % 16 - 16, (ids + i) % 16),) for i in range(5)]
            yield {'name': str(dtype).removeprefix('torch.'), 'model': Lookup('index', dtype),
                   'inputs': (ids,), 'variants': variants, 'tolerance': tol, 'normal_replay': True,
                   'invalid_inputs': [(torch.full_like(ids, value),) for value in (-17, 16, 2**32 - 1)],
                   'export_options': {'region_fusion': 'off'}}
        return
    if family == 'gather':
        for name, shape, size, axis, dtype, index_dtype, row in (
            ('vector', (32,), (8,), 0, torch.float32, torch.int32, False),
            ('columns', (4, 16), (3, 8), -1, torch.float32, torch.int64, False),
            ('spatial', (2, 8, 4), (2, 3, 3), -2, torch.bfloat16, torch.int64, False),
            ('leading', (8, 5), (3, 4), 0, torch.float32, torch.int32, False),
            ('rank4', (2, 4, 3, 5), (2, 2, 3, 3), -3, torch.float32, torch.int64, False),
            ('rank5', (2, 2, 3, 2, 4), (2, 2, 2, 1, 3), 2, torch.bfloat16, torch.int64, False),
            ('row', (1, 8, 16), (1, 4), 1, torch.float32, torch.int64, True),
        ):
            table = torch.randn(shape, dtype=dtype)
            table.flatten()[:5] = torch.tensor([-0., 0., float('inf'), -float('inf'), float('nan')], dtype=dtype)
            if dtype == torch.float32:
                table.view(torch.int32).flatten()[4] = 0x7fc01234
            else:
                table.view(torch.int16).flatten()[4] = 0x7fc5
            dim_size = shape[axis]
            ids = torch.arange(torch.Size(size).numel(), dtype=index_dtype).reshape(size) % dim_size
            variants = [(table, (ids + i) % dim_size) for i in range(5)]
            invalid = (-1, dim_size, 2**32 + 1) if index_dtype == torch.int64 else (-1, dim_size)
            model = Gather(axis, row)
            yield {'name': name, 'model': model, 'inputs': variants[0], 'variants': variants,
                   'invalid_inputs': [(table, torch.full_like(ids, value)) for value in invalid],
                   'tolerance': tol, 'bit_reference': model.bit_reference, 'normal_replay': True,
                   'export_options': {'region_fusion': 'off'}}
        return
    if family == 'cumsum':
        x = torch.tensor([
            [2**31 - 1, 1, 2**31 - 1, 1, -1, -2**31, -1, 7],
            [-2**31, -1, -2**31, -1, 1, 2**31 - 1, 1, -7],
            [65535, 65535, -65536, -65537, 5, 0, -7, 9],
            [-1, 2, -3, 4, -5, 6, -7, 8],
        ], dtype=torch.int32)
        for name, dim, values in (
            ('last', -1, x), ('first', 0, x.T.contiguous()), ('vector', 0, x[0].clone()),
            ('cross_tile', -1, x[:2].repeat(1, 17)[:, :129].contiguous()),
        ):
            axis = dim % values.ndim
            variants = [(values.roll(i, axis),) for i in range(5)]
            yield {'name': name, 'model': Int32Scan(dim), 'inputs': variants[0], 'variants': variants,
                   'tolerance': tol, 'export_options': {'region_fusion': 'off'}}
        return
    if family == 'tensor-mask':
        for dtype, tiny in ((torch.float32, 2**-149), (torch.bfloat16, 2**-133)):
            controls = [-float('inf'), -5., -tiny, -0., 0., tiny, float('inf'), float('nan')]
            for broadcast in (False, True):
                left = torch.tensor(controls, dtype=dtype)
                right = torch.tensor(controls[::-1], dtype=dtype)
                values = torch.arange(8, dtype=dtype)
                if broadcast:
                    left, right, values = left.reshape(2, 4), right[:4].reshape(1, 4), values.reshape(2, 4)
                variants = [(values + i, left.roll(i, -1), right.roll(i * 2, -1)) for i in range(5)]
                name = str(dtype).removeprefix('torch.') + ('-broadcast' if broadcast else '-same')
                yield {'name': name, 'model': TensorCompareMask(),
                       'inputs': variants[0], 'variants': variants, 'tolerance': tol,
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
    parser.add_argument('--family', choices=('layout', 'mask', 'tensor-mask', 'lookup', 'external-lookup', 'advanced-lookup',
                                             'gather', 'cumsum', 'norm', 'dropout'), required=True)
    parser.add_argument('--case')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.manual_seed(47)
    selected = [case for case in cases(args.family) if not args.case or case['name'] == args.case]
    if not selected:
        parser.error('unknown case for this family')
    rows = run_cases(selected, args.out, compile_workers=2)
    return 0 if all(row['status'] == 'passed' for row in rows) else 1


if __name__ == '__main__':
    raise SystemExit(main())
