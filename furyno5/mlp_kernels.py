"""Reusable BF16 gated MLP TCL; numerical/NPU acceptance is contract-scoped.

These newly expressed TCL kernels are not the previously compiled Torch artifacts.
Their numerical and hardware acceptance remain separate gates.
"""
from __future__ import annotations
import furiosa.tcl as tcl


@tcl.tensor_operation
def mm(x, weight, to):
    return tcl.commit.typecast(tcl.operation.contract(x, weight, to=to), tcl.bf16)


@tcl.tensor_operation
def sigmoid(x):
    return tcl.commit.typecast(tcl.operation.sigmoid(x), tcl.f32)


@tcl.tensor_operation
def silu(x, sig):
    return tcl.commit.typecast(tcl.operation.mulf(x, sig), tcl.bf16)


@tcl.tensor_operation
def product(x, y):
    return tcl.commit.typecast(tcl.operation.mulf(x, y), tcl.bf16)


@tcl.kernel
def baseline(x: tcl.Tensor[tcl.bf16, [M, H]],
             gate: tcl.Tensor[tcl.bf16, [N, H]],
             up: tcl.Tensor[tcl.bf16, [N, H]],
             down: tcl.Tensor[tcl.bf16, [H, N]]) -> tcl.Tensor[tcl.bf16, [M, H]]:
    g = mm(x, gate, [M, N])
    u = mm(x, up, [M, N])
    return mm(product(silu(g, sigmoid(g)), u), down, [M, H])


@tcl.kernel
def packed(x: tcl.Tensor[tcl.bf16, [M, H]],
           gate_up: tcl.Tensor[tcl.bf16, [NN, H]],
           down: tcl.Tensor[tcl.bf16, [H, N]]) -> tcl.Tensor[tcl.bf16, [M, H]]:
    tcl.static_assert(NN.size == 2 * N.size)
    joined = mm(x, gate_up, [M, NN])
    g = tcl.slice(joined, NN, 0, output_axis=N)
    u = tcl.slice(joined, NN, N.size, output_axis=N)
    return mm(product(silu(g, sigmoid(g)), u), down, [M, H])
