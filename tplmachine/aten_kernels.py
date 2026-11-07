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
