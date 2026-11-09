"""Optional public SDK kernels; imported only by explicit NPU preparation."""
from __future__ import annotations

import furiosa.tcl as tcl


@tcl.tensor_operation
def contraction(lhs, rhs, to):
    accum = tcl.operation.contract(lhs, rhs, to=to)
    return tcl.commit.typecast(accum, tcl.bf16)


@tcl.kernel
def mm(
    lhs: tcl.Tensor[tcl.bf16, [M, K]],
    rhs: tcl.Tensor[tcl.bf16, [K, N]],
) -> tcl.Tensor[tcl.bf16, [M, N]]:
    return contraction(lhs, rhs, [M, N])


@tcl.kernel
def bmm(lhs: tcl.Tensor[tcl.bf16, [B, M, K]],
        rhs: tcl.Tensor[tcl.bf16, [B, K, N]]) -> tcl.Tensor[tcl.bf16, [B, M, N]]:
    return contraction(lhs, rhs, [B, M, N])


@tcl.kernel
def linear(lhs: tcl.Tensor[tcl.bf16, [M, K]],
           rhs: tcl.Tensor[tcl.bf16, [N, K]]) -> tcl.Tensor[tcl.bf16, [M, N]]:
    return contraction(lhs, rhs, [M, N])


@tcl.kernel
def batch_linear(lhs: tcl.Tensor[tcl.bf16, [B, M, K]],
                 rhs: tcl.Tensor[tcl.bf16, [N, K]]) -> tcl.Tensor[tcl.bf16, [B, M, N]]:
    return contraction(lhs, rhs, [B, M, N])


@tcl.tensor_operation
def biased_contraction(lhs, rhs, bias, to):
    accum = tcl.operation.contract(lhs, rhs, to=to)
    accum = tcl.operation.addf(accum, bias)
    return tcl.commit.typecast(accum, tcl.bf16)


@tcl.kernel
def batch_linear_bias(lhs: tcl.Tensor[tcl.bf16, [B, M, K]],
                      rhs: tcl.Tensor[tcl.bf16, [N, K]],
                      bias: tcl.Tensor[tcl.bf16, [N]]) -> tcl.Tensor[tcl.bf16, [B, M, N]]:
    return biased_contraction(lhs, rhs, bias, [B, M, N])
