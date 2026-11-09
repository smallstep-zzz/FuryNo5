"""Public TCL BF16 pointwise/closed-region kernels for explicit export.

Numerical and device-execution acceptance belongs to the caller's NPU tests.
"""
from __future__ import annotations

import furiosa.tcl as tcl


@tcl.tensor_operation
def add_values(lhs, rhs):
    return tcl.commit.typecast(tcl.operation.addf(lhs, rhs), tcl.bf16)


@tcl.tensor_operation
def relu_values(value):
    # Ordered comparison leaves NaN and signed zero on the original-value arm.
    return tcl.commit.typecast(tcl.operation.where(value < 0.0, 0.0, value), tcl.bf16)


@tcl.tensor_operation
def contract_rounded(lhs, weight, to):
    accum = tcl.operation.contract(lhs, weight, to=to)
    return tcl.commit.typecast(accum, tcl.bf16)


@tcl.tensor_operation
def contract_bias_rounded(lhs, weight, bias, to):
    accum = tcl.operation.contract(lhs, weight, to=to)
    biased = tcl.operation.addf(accum, bias)
    return tcl.commit.typecast(biased, tcl.bf16)


@tcl.kernel
def add(lhs: tcl.Tensor[tcl.bf16, [M, N]], rhs: tcl.Tensor[tcl.bf16, [M, N]]) -> tcl.Tensor[tcl.bf16, [M, N]]:
    return add_values(lhs, rhs)


@tcl.kernel
def relu(value: tcl.Tensor[tcl.bf16, [M, N]]) -> tcl.Tensor[tcl.bf16, [M, N]]:
    return relu_values(value)


@tcl.kernel
def add_3d(lhs: tcl.Tensor[tcl.bf16, [B, M, N]], rhs: tcl.Tensor[tcl.bf16, [B, M, N]]) -> tcl.Tensor[tcl.bf16, [B, M, N]]:
    return add_values(lhs, rhs)


@tcl.kernel
def relu_3d(value: tcl.Tensor[tcl.bf16, [B, M, N]]) -> tcl.Tensor[tcl.bf16, [B, M, N]]:
    return relu_values(value)


@tcl.kernel
def linear_relu(lhs: tcl.Tensor[tcl.bf16, [M, K]], weight: tcl.Tensor[tcl.bf16, [N, K]]) -> tcl.Tensor[tcl.bf16, [M, N]]:
    rounded = contract_rounded(lhs, weight, [M, N])
    return relu_values(rounded)


@tcl.kernel
def linear_bias_relu(lhs: tcl.Tensor[tcl.bf16, [M, K]], weight: tcl.Tensor[tcl.bf16, [N, K]], bias: tcl.Tensor[tcl.bf16, [N]]) -> tcl.Tensor[tcl.bf16, [M, N]]:
    rounded = contract_bias_rounded(lhs, weight, bias, [M, N])
    return relu_values(rounded)


@tcl.kernel
def batch_linear_relu(lhs: tcl.Tensor[tcl.bf16, [B, M, K]], weight: tcl.Tensor[tcl.bf16, [N, K]]) -> tcl.Tensor[tcl.bf16, [B, M, N]]:
    rounded = contract_rounded(lhs, weight, [B, M, N])
    return relu_values(rounded)


@tcl.kernel
def batch_linear_bias_relu(lhs: tcl.Tensor[tcl.bf16, [B, M, K]], weight: tcl.Tensor[tcl.bf16, [N, K]], bias: tcl.Tensor[tcl.bf16, [N]]) -> tcl.Tensor[tcl.bf16, [B, M, N]]:
    rounded = contract_bias_rounded(lhs, weight, bias, [B, M, N])
    return relu_values(rounded)
