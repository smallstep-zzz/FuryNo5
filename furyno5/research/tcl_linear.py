"""Public TCL BF16 linear: retain FP32 contraction result through bias addition."""
from __future__ import annotations

import furiosa.tcl as tcl
from furiosa.tcl import commit, operation


@tcl.tensor_operation
def contract_bias(lhs, weight, bias, to):
    accum = operation.contract(lhs, weight, to=to)
    biased = operation.addf(accum, bias)
    return commit.typecast(biased, tcl.bf16)


@tcl.kernel
def linear_bias(
    lhs: tcl.Tensor[tcl.bf16, [M, K]],
    weight: tcl.Tensor[tcl.bf16, [N, K]],
    bias: tcl.Tensor[tcl.bf16, [N]],
) -> tcl.Tensor[tcl.bf16, [M, N]]:
    return contract_bias(lhs, weight, bias, [M, N])


def build(contract, plan):
    import math
    import torch
    from furiosa.torch import TclModule
    from ..io import InputError
    if (contract['family'] != 'linear' or not contract['attributes'].get('bias')
            or any(v['dtype'] != 'bfloat16' for v in contract['inputs']) or plan.separate_bias):
        raise InputError('TCL linear requires BF16 biased linear with fused bias semantics')
    class Linear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kernel = TclModule(linear_bias)
        def forward(self, x, weight, bias):
            shape = x.shape
            flat = x.reshape(-1, shape[-1])
            width = contract['attributes']['out_features']
            step = math.ceil(width / plan.split)
            parts = [self.kernel(flat, weight[i:i+step], bias[i:i+step])[0]
                     for i in range(0, width, step)]
            result = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
            return result.reshape(*shape[:-1], width)
    return Linear()
