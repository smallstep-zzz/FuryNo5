"""Base-only public tactics for two tiny VE compiler search hot spots."""
from __future__ import annotations
import furiosa.tcl as tcl
from tplmachine.research.tiny_mm import product,sum_product

@tcl.kernel
def mm(lhs:tcl.Tensor[tcl.bf16,[M,K]],rhs:tcl.Tensor[tcl.bf16,[K,N]]) -> tcl.Tensor[tcl.bf16,[M,N]]:
    expanded:tcl.f32[M,K,N]=product(lhs,rhs,compiler_hints=tcl.context(population_mode=['base']))
    return sum_product(expanded,[K],compiler_hints=tcl.context(population_mode=['base']))
