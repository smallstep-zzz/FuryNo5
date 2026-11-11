"""Qualify mixed integer/float rules and device-side packing on RNGD."""

import argparse

from feature_acceptance import run_cases


def cases():
    import torch

    class BroadcastAdd(torch.nn.Module):
        def forward(self, value, offsets):
            return offsets + value

    class StridedSubtract(torch.nn.Module):
        def forward(self, value, offsets):
            return value - offsets.transpose(0, 1)

    offsets = torch.tensor([4097, 4095, 16777217, -(2**31)], dtype=torch.int32).reshape(1, 4, 1)
    value = torch.tensor([-4096., 4096., -16777216., 2**31], dtype=torch.bfloat16)
    value = value.reshape(1, 1, 1, 4, 1).expand(2, 1, 1, 4, 8).clone()
    yield {'name': 'bf16_i32_rank5_broadcast', 'model': BroadcastAdd(),
           'inputs': (value, offsets), 'tolerance': {'atol': 0, 'rtol': 0},
           'variants': [(value, offsets + n) for n in range(5)]}
    value = torch.arange(128, dtype=torch.float32).reshape(16, 8)
    offsets = torch.arange(128, dtype=torch.int32).reshape(8, 16)
    yield {'name': 'fp32_i32_transposed_subtract', 'model': StridedSubtract(),
           'inputs': (value, offsets), 'tolerance': {'atol': 0, 'rtol': 0},
           'variants': [(value - n, offsets + n) for n in range(5)]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    rows = run_cases(cases(), args.out, compile_workers=2)
    raise SystemExit(any(row['status'] != 'passed' for row in rows))
