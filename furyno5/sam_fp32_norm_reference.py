"""CPU-only stages for aligned FP32 LayerNorm on PyTorch 2.10 x86.

Reduction order follows the public PyTorch v2.10.0 CPU sources
``aten/src/ATen/native/cpu/moments_utils.h`` and ``layer_norm_kernel.cpp``.
The use of ``torch.addcmul`` as FMA is specific to the tested CPU build.
"""

import math
from typing import NamedTuple

import torch


FMA_SITES = ("chunk_mean", "chunk_m2", "stack_m2", "lane_mean", "lane_m2", "affine")


class LayerNormStages(NamedTuple):
    y: torch.Tensor
    mean: torch.Tensor
    variance: torch.Tensor
    rstd: torch.Tensor


@torch.no_grad()
def fp32_layer_norm_reference(x, weight, bias, eps=1e-5, *, unfused_site=None):
    """Return diagnostic output and statistics for FP32 rows with both affine tensors."""
    # LayerNorm uses REGISTER_DISPATCH, which falls through to AVX2 on AVX512 hosts.
    lanes = 8
    if x.ndim == 0 or x.numel() == 0 or x.shape[-1] % lanes:
        raise ValueError("expected nonempty rows aligned to 8 FP32 lanes")
    if any(t.device.type != "cpu" or t.dtype != torch.float32 for t in (x, weight, bias)):
        raise ValueError("expected CPU FP32 input and affine tensors")
    width = x.shape[-1]
    if weight.shape != (width,) or bias.shape != (width,):
        raise ValueError("expected one FP32 weight and bias per column")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("expected finite positive epsilon")
    if unfused_site is not None and unfused_site not in FMA_SITES:
        raise ValueError("unknown FMA site")

    def mul_add(site, addend, left, right):
        if site == unfused_site:
            return addend + left * right
        return torch.addcmul(addend, left, right)

    return _layer_norm_stages(x, weight, bias, eps, mul_add, torch.rsqrt,
                              lambda value: x.new_tensor(value))


def _layer_norm_stages(x, weight, bias, eps, mul_add, rsqrt, scalar):
    """Keep one stage ordering for CPU reference and device experiments."""
    lanes, chunk_size = 8, 16
    width = x.shape[-1]

    def merge_vectors(destination, source):
        count, mean, m2 = destination
        extra, other_mean, other_m2 = source
        total = count + extra
        delta = other_mean - mean
        scaled_delta = delta * (extra / total if total else 0)
        m2 = mul_add("stack_m2", m2 + other_m2, delta * count, scaled_delta)
        return total, mean + scaled_delta, m2

    rows = x.contiguous().reshape(-1, width)
    vectors = rows.reshape(rows.shape[0], -1, lanes)
    def accumulate(values, axis):
        shape = tuple(values.shape[:axis]) + tuple(values.shape[axis+1:])
        mean = m2 = rows.new_zeros(shape)
        for step, value in enumerate(values.unbind(dim=axis), start=1):
            delta = value - mean
            mean = mul_add("chunk_mean", mean, scalar(1 / step), delta)
            m2 = mul_add("chunk_m2", m2, delta, value - mean)
        return mean, m2

    if vectors.shape[1] % chunk_size == 0:
        # Independent chunks can share each update without changing merge order.
        grouped = vectors.reshape(rows.shape[0], -1, chunk_size, lanes)
        means, m2s = accumulate(grouped, 2)
        partials = [(chunk_size, mean, m2) for mean, m2 in zip(means.unbind(1), m2s.unbind(1))]
    else:
        partials = [(chunk.shape[1], *accumulate(chunk, 1)) for chunk in vectors.split(chunk_size, dim=1)]
    depth = (len(partials) - 1).bit_length()
    zero = rows.new_zeros((rows.shape[0], lanes))
    empty_stack = (0, zero, zero)
    stack = [empty_stack] * max(depth, 1)
    for index, partial in enumerate(partials):
        stack[0] = merge_vectors(stack[0], partial)
        mask = index + 1
        for level in range(1, depth):
            if mask & 1:
                break
            stack[level] = merge_vectors(stack[level], stack[level - 1])
            stack[level - 1] = empty_stack
            mask >>= 1
    for entry in stack[1:]:
        stack[0] = merge_vectors(stack[0], entry)

    count = 0
    mean = rows.new_zeros(rows.shape[0])
    m2 = torch.zeros_like(mean)
    per_lane, lane_means, lane_m2s = stack[0]
    for lane_mean, lane_m2 in zip(lane_means.unbind(1), lane_m2s.unbind(1)):
        total = count + per_lane
        fraction = scalar(per_lane / total)
        delta = lane_mean - mean
        mean = mul_add("lane_mean", mean, fraction, delta)
        correction = mul_add("lane_m2", lane_m2, delta * delta * fraction, scalar(count))
        m2 = m2 + correction
        count = total

    stats_shape = (*x.shape[:-1], 1)
    mean = mean.reshape(stats_shape)
    variance = (m2 / width).reshape(stats_shape)
    # CPU AVX2 rsqrt does FP32 sqrt then division, matching native LayerNorm.
    rstd = rsqrt(variance + eps)
    standardized = (rows.reshape(x.shape) - mean) * rstd
    y = mul_add("affine", bias, standardized, weight)
    return LayerNormStages(y.contiguous(), mean, variance, rstd)
