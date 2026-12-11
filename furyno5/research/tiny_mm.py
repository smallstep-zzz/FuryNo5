"""Bounded public VE alternative for tiny finite BF16 corpus matrix products."""
from __future__ import annotations
import furiosa.tcl as tcl

@tcl.tensor_operation
def product(lhs,rhs):
    return tcl.commit.typecast(tcl.operation.mulf(lhs,rhs),tcl.f32)

@tcl.tensor_operation
def sum_product(value,axes):
    return tcl.commit.typecast(tcl.operation.reduce(value,axes=axes),tcl.bf16)

@tcl.kernel
def mm(lhs:tcl.Tensor[tcl.bf16,[M,K]],rhs:tcl.Tensor[tcl.bf16,[K,N]]) -> tcl.Tensor[tcl.bf16,[M,N]]:
    expanded:tcl.f32[M,K,N]=product(lhs,rhs)
    return sum_product(expanded,[K])
