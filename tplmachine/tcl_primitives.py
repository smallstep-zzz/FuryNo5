"""Public TCL value kernels; admission and NPU evidence are separate."""
from __future__ import annotations
import furiosa.tcl as tcl


@tcl.tensor_operation
def product(a,b):
    return tcl.commit.typecast(tcl.operation.mulf(a,b),tcl.bf16)


@tcl.tensor_operation
def add(a,b):
    return tcl.commit.typecast(tcl.operation.addf(a,b),tcl.bf16)


@tcl.tensor_operation
def negative(a):
    return tcl.commit.typecast(tcl.operation.negf(a),tcl.bf16)


@tcl.kernel
def partial_rope(x:tcl.Tensor[tcl.bf16,[B,H,T,D]],
                 cos:tcl.Tensor[tcl.bf16,[B,T,R]],sin:tcl.Tensor[tcl.bf16,[B,T,R]],
                 Half:tcl.Axis,Rest:tcl.Axis) -> tcl.Tensor[tcl.bf16,[B,H,T,D]]:
    rotated=tcl.slice(x,D,0,output_axis=R)
    left=tcl.slice(rotated,R,0,output_axis=Half)
    right=tcl.slice(rotated,R,Half.size,output_axis=Half)
    swapped=tcl.concat([negative(right),left],output_axis_at=(R,3))
    result=add(product(rotated,cos),product(swapped,sin))
    tail=tcl.slice(x,D,R.size,output_axis=Rest)
    return tcl.concat([result,tail],output_axis_at=(D,3))


@tcl.kernel
def iota_i64(N:tcl.Axis) -> tcl.Tensor[tcl.i64,[N]]:
    return tcl.arange(N,element_type=tcl.i64)


@tcl.kernel
def iota_i32(N:tcl.Axis) -> tcl.Tensor[tcl.i32,[N]]:
    return tcl.arange(N,element_type=tcl.i32)
