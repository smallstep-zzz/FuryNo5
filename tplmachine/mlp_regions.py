"""Two complete stateless MLPs, preserving every BF16 intermediate boundary."""
from __future__ import annotations
import furiosa.tcl as tcl
from .mlp_kernels import mm,product,silu,sigmoid


@tcl.kernel
def block(x: tcl.Tensor[tcl.bf16, [M, H]],
          gate_up: tcl.Tensor[tcl.bf16, [NN, H]],
          down: tcl.Tensor[tcl.bf16, [H, N]]) -> tcl.Tensor[tcl.bf16, [M, H]]:
    # Parent owns NN == 2*N; SDK2026.4 rejects redefinition in a callee.
    joined = mm(x, gate_up, [M, NN])
    g = tcl.slice(joined, NN, 0, output_axis=N)
    u = tcl.slice(joined, NN, N.size, output_axis=N)
    return mm(product(silu(g, sigmoid(g)), u), down, [M, H])


@tcl.kernel
def pair(x: tcl.Tensor[tcl.bf16, [M, H]],
         gate_up1: tcl.Tensor[tcl.bf16, [NN, H]],
         down1: tcl.Tensor[tcl.bf16, [H, N]],
         gate_up2: tcl.Tensor[tcl.bf16, [NN, H]],
         down2: tcl.Tensor[tcl.bf16, [H, N]]) -> tcl.Tensor[tcl.bf16, [M, H]]:
    tcl.static_assert(NN.size == 2 * N.size)
    y = block(x, gate_up1, down1)
    return block(y, gate_up2, down2)
