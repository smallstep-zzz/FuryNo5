"""Shared FP32 high/low transforms and public EDSL kernels.

Exactness requires finite, normal intermediates without overflow or FTZ.
These helpers do not establish universal FMA or a qualified operator route.
"""
from __future__ import annotations

def two_sum(left, right):
    """FP32 high/low sum; exactness requires no intermediate overflow/FTZ."""
    import torch
    if any(tensor.dtype != torch.float32 for tensor in (left,right)):
        raise ValueError('two_sum requires FP32 operands')
    total = left+right
    recovered = total-left
    error = (left-(total-recovered))+(right-recovered)
    return total,error

def two_product(left, right):
    """FP32 high/low product; exactness requires normal, finite intermediates."""
    import torch
    if any(tensor.dtype != torch.float32 for tensor in (left,right)):
        raise ValueError('two_product requires FP32 operands')
    # A 12-bit split keeps the high-part product exactly representable in FP32.
    left_hi = (left.contiguous().view(torch.int32) & -4096).view(torch.float32)
    right_hi = (right.contiguous().view(torch.int32) & -4096).view(torch.float32)
    left_lo, right_lo = left-left_hi, right-right_hi
    product = left*right
    error1 = product-left_hi*right_hi
    error2 = error1-left_lo*right_hi
    error3 = error2-left_hi*right_lo
    product_error = left_lo*right_lo-error3
    return product,product_error

def public_precision_primitives():
    """Public EDSL scalar operations and rank1 high/low research kernels.

    The pair kernels materialize each operation and return both components.
    Callers retain the same finite/normal-intermediate preconditions as the CPU
    helpers; availability does not establish NPU numerical acceptance.
    """
    import furiosa.tcl as tcl
    op = tcl.operation

    @tcl.tensor_operation
    def split_high(value):
        integer = op.reinterpret_as_int(value)
        high_bits = op.bit_andi(integer,-4096)
        high = op.reinterpret_as_float(high_bits)
        return high

    @tcl.tensor_operation
    def multiply(left,right):
        result = op.mulf(left,right)
        return result

    @tcl.tensor_operation
    def add(left,right):
        result = op.addf(left,right)
        return result

    @tcl.tensor_operation
    def subtract(left,right):
        result = op.subf(left,right)
        return result

    @tcl.kernel
    def sum_pair(left: tcl.f32[N], right: tcl.f32[N]) -> tuple[tcl.f32[N],tcl.f32[N]]:
        total: tcl.f32[N] = add(left,right)
        recovered: tcl.f32[N] = subtract(total,left)
        first_part: tcl.f32[N] = subtract(total,recovered)
        first_error: tcl.f32[N] = subtract(left,first_part)
        second_error: tcl.f32[N] = subtract(right,recovered)
        error: tcl.f32[N] = add(first_error,second_error)
        return total,error

    @tcl.kernel
    def product_pair(left: tcl.f32[N], right: tcl.f32[N]) -> tuple[tcl.f32[N],tcl.f32[N]]:
        left_hi: tcl.f32[N] = split_high(left)
        right_hi: tcl.f32[N] = split_high(right)
        left_lo: tcl.f32[N] = subtract(left,left_hi)
        right_lo: tcl.f32[N] = subtract(right,right_hi)
        product: tcl.f32[N] = multiply(left,right)
        high_product: tcl.f32[N] = multiply(left_hi,right_hi)
        error1: tcl.f32[N] = subtract(product,high_product)
        low_high: tcl.f32[N] = multiply(left_lo,right_hi)
        error2: tcl.f32[N] = subtract(error1,low_high)
        high_low: tcl.f32[N] = multiply(left_hi,right_lo)
        error3: tcl.f32[N] = subtract(error2,high_low)
        low_product: tcl.f32[N] = multiply(left_lo,right_lo)
        error: tcl.f32[N] = subtract(low_product,error3)
        return product,error

    return {'add':add,'sub':subtract,'mul':multiply,'split_high':split_high,
            'two_sum':sum_pair,'two_product':product_pair}
