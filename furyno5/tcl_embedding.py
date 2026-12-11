"""Public TCL inference embedding with an FP32 or BF16 table and int32 indices.

Callers must admit indices in [0,V); no implicit host cast or model fallback.
"""
from __future__ import annotations
import furiosa.tcl as tcl


@tcl.kernel
def embedding_1d(weight:tcl.Tensor[tcl.bf16,[V,D]],indices:tcl.Tensor[tcl.i32,[I]]) -> tcl.Tensor[tcl.bf16,[I,D]]:
    return tcl.gather(weight,indices,axis=V)


@tcl.kernel
def embedding_2d(weight:tcl.Tensor[tcl.bf16,[V,D]],indices:tcl.Tensor[tcl.i32,[B,T]]) -> tcl.Tensor[tcl.bf16,[B,T,D]]:
    return tcl.gather(weight,indices,axis=V)


@tcl.kernel
def embedding_fp32_1d(weight:tcl.Tensor[tcl.f32,[V,D]],indices:tcl.Tensor[tcl.i32,[I]]) -> tcl.Tensor[tcl.f32,[I,D]]:
    return tcl.gather(weight,indices,axis=V)


@tcl.kernel
def embedding_fp32_2d(weight:tcl.Tensor[tcl.f32,[V,D]],indices:tcl.Tensor[tcl.i32,[B,T]]) -> tcl.Tensor[tcl.f32,[B,T,D]]:
    return tcl.gather(weight,indices,axis=V)
