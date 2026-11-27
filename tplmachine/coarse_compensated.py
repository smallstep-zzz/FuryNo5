"""Opt-in public TCL composition of 2..3 compensated Conv + SiLU stages.

This candidate is not registered with export, compilation, or package caches.
The ABI remains FP32; intermediate BF16 round-trips and FP32 writes are explicit.
Finite values and correctly prepared hi/lo weights are caller preconditions.
Source emission/CPU simulation does not qualify an NPU signature.
The retained two-stage NPU probe failed its fixed numerical gate; no signature
is accepted and this module must remain opt-in research code. See the YOLO11
coarse validation report before considering further integration.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from math import prod


@dataclass(frozen=True)
class CompensatedPlan:
    stages: tuple
    input_shapes: tuple
    output_shape: tuple
    written_tensor_bytes: int
    logical_bytes: int


@dataclass(frozen=True)
class CompensatedSource:
    dsl: str
    sha256: str
    plan: CompensatedPlan
    tcl_roots: int = 1


def _shape(value):
    if (not isinstance(value, (tuple, list)) or len(value) != 4
            or any(type(d) is not int or d <= 0 for d in value)):
        raise ValueError('shapes must be four positive static integers')
    return tuple(value)


def _pair(value, name, minimum):
    value = (value, value) if type(value) is int else value
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(d) is not int or d < minimum for d in value)):
        raise ValueError(f'{name} must be a pair of integers >= {minimum}')
    return tuple(value)


def plan_compensated_chain(stages, *, max_logical_bytes=512 << 20):
    """Validate a linear chain, independent of Torch and the installed SDK.

    Each stage has exactly input_shape, weight_shape, padding and stride. Shapes
    are contiguous NCHW/KCRS, batch 1, ordinary 1x1 or 3x3, dilation 1. Padding
    is symmetric per spatial axis; stride may differ by axis. Branches, live-outs,
    grouped/dilated convolutions and alternate dtypes are outside this interface.
    Inputs are x, then (weight_hi, weight_lo, bias) for each stage, all frozen f32.

    logical_bytes sums ABI input storage and every explicitly written tensor,
    including the final output. Sliding windows are fetched, never written; this
    bound is not a compiler RAM or physical HBM guarantee.
    """
    if type(max_logical_bytes) is not int or not 0 < max_logical_bytes <= 512 << 20:
        raise ValueError('logical memory limit must be positive and <= 512 MiB')
    if not isinstance(stages, (tuple, list)) or not 2 <= len(stages) <= 3:
        raise ValueError('compensated chain requires 2..3 stages')
    normalized, inputs, written, previous = [], [], 0, None
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) != {
                'input_shape', 'weight_shape', 'padding', 'stride'}:
            raise ValueError('stage requires input_shape, weight_shape, padding and stride only')
        shape, weight = _shape(stage['input_shape']), _shape(stage['weight_shape'])
        padding = _pair(stage['padding'], 'padding', 0)
        stride = _pair(stage['stride'], 'stride', 1)
        n, c, h, w = shape
        k, wc, kh, kw = weight
        if n != 1 or wc != c or (kh, kw) not in ((1, 1), (3, 3)):
            raise ValueError('only batch1 ordinary dense 1x1/3x3 convolutions are admitted')
        if previous is not None and previous != shape:
            raise ValueError('stage input must match the preceding producer output')
        u = (h + 2 * padding[0] - kh) // stride[0] + 1
        v = (w + 2 * padding[1] - kw) // stride[1] + 1
        if u <= 0 or v <= 0:
            raise ValueError('convolution output spatial dimensions must be positive')
        if not inputs:
            inputs.append(shape)
        inputs.extend((weight, weight, (k,)))
        previous = (n, k, u, v)
        normalized.append((shape, weight, padding, stride, previous))
        # high/low BF16 + high/residual/low FP32, then 8 FP32 output writes.
        written += 16 * prod(shape) + 32 * prod(previous)
    logical = written + 4 * sum(prod(s) for s in inputs)
    if logical > max_logical_bytes:
        raise ValueError('compensated chain exceeds its logical tensor memory bound')
    return CompensatedPlan(tuple(normalized), tuple(inputs), previous, written, logical)


@lru_cache(maxsize=1)
def _kernels():
    """Public SDK Python eDSL only; importing this module does not load the SDK."""
    import furiosa.tcl as tcl

    @tcl.tensor_operation
    def round_bf16(value):
        # Match public SDK typecast._same_family_cast's fetch conversion.
        fetched = tcl.fetch.typecast(value, tcl.bf16)
        return tcl.commit(fetched, tcl.bf16)

    @tcl.tensor_operation
    def widen(value):
        return tcl.commit.typecast(tcl.fetch.typecast(value, tcl.f32), tcl.f32)

    @tcl.tensor_operation
    def subtract(left, right):
        return tcl.commit.typecast(tcl.operation.subf(left, right), tcl.f32)

    @tcl.tensor_operation
    def add(left, right):
        return tcl.commit.typecast(tcl.operation.addf(left, right), tcl.f32)

    @tcl.tensor_operation
    def sigmoid(value):
        return tcl.commit.typecast(tcl.operation.sigmoid(value), tcl.f32)

    @tcl.tensor_operation
    def product(left, right):
        return tcl.commit.typecast(tcl.operation.mulf(left, right), tcl.f32)

    @tcl.tensor_operation
    def convolution(value, weight, N, K, H, W, R, S, U, V, ph, pw, sh, sw):
        # Same public pad/slide/contract sequence as the retained convolution.
        padded_h = tcl.fetch.pad(value, axis=H, left=ph, right=ph, fill=0.0)
        padded = tcl.fetch.pad(padded_h, axis=W, left=pw, right=pw, fill=0.0)
        rows = tcl.fetch.slide(padded, axis=H, frame_axis=U, window_axis=R,
                               stride=sh, dilation=1)
        windows = tcl.fetch.slide(rows, axis=W, frame_axis=V, window_axis=S,
                                  stride=sw, dilation=1)
        contracted = tcl.operation.contract(windows, weight, to=[N, K, U, V])
        # Preserve the baseline conv(..., zero_bias) addition before its write.
        return tcl.commit.typecast(tcl.operation.addf(contracted, 0.0), tcl.f32)

    @tcl.kernel
    def compensated_stage(value: tcl.Tensor[tcl.f32, [N, C, H, W]],
                          weight_hi: tcl.Tensor[tcl.f32, [K, C, R, S]],
                          weight_lo: tcl.Tensor[tcl.f32, [K, C, R, S]],
                          bias: tcl.Tensor[tcl.f32, [K]], U: tcl.Axis, V: tcl.Axis,
                          ph: tcl.constexpr[int], pw: tcl.constexpr[int],
                          sh: tcl.constexpr[int], sw: tcl.constexpr[int]
                          ) -> tcl.Tensor[tcl.f32, [N, K, U, V]]:
        high_bf16 = round_bf16(value)
        high = widen(high_bf16)
        residual = subtract(value, high)
        low_bf16 = round_bf16(residual)
        low = widen(low_bf16)
        hh = convolution(high, weight_hi, N=N, K=K, H=H, W=W, R=R, S=S,
                         U=U, V=V, ph=ph, pw=pw, sh=sh, sw=sw)
        hl = convolution(high, weight_lo, N=N, K=K, H=H, W=W, R=R, S=S,
                         U=U, V=V, ph=ph, pw=pw, sh=sh, sw=sw)
        lh = convolution(low, weight_hi, N=N, K=K, H=H, W=W, R=R, S=S,
                         U=U, V=V, ph=ph, pw=pw, sh=sh, sw=sw)
        pair = add(hh, hl)
        triple = add(pair, lh)
        biased = add(triple, bias)
        sig = sigmoid(biased)
        activated = product(biased, sig)
        return activated

    @tcl.kernel
    def compensated_chain2(
            x: tcl.Tensor[tcl.f32, [N, C, H, W]],
            wh0: tcl.Tensor[tcl.f32, [K0, C, R0, S0]],
            wl0: tcl.Tensor[tcl.f32, [K0, C, R0, S0]], b0: tcl.Tensor[tcl.f32, [K0]],
            wh1: tcl.Tensor[tcl.f32, [K1, K0, R1, S1]],
            wl1: tcl.Tensor[tcl.f32, [K1, K0, R1, S1]], b1: tcl.Tensor[tcl.f32, [K1]],
            U0: tcl.Axis, V0: tcl.Axis, U1: tcl.Axis, V1: tcl.Axis,
            ph0: tcl.constexpr[int], pw0: tcl.constexpr[int],
            sh0: tcl.constexpr[int], sw0: tcl.constexpr[int],
            ph1: tcl.constexpr[int], pw1: tcl.constexpr[int],
            sh1: tcl.constexpr[int], sw1: tcl.constexpr[int]
            ) -> tcl.Tensor[tcl.f32, [N, K1, U1, V1]]:
        y0 = compensated_stage(x, wh0, wl0, b0, U0, V0, ph0, pw0, sh0, sw0)
        y1 = compensated_stage(y0, wh1, wl1, b1, U1, V1, ph1, pw1, sh1, sw1)
        return y1

    @tcl.kernel
    def compensated_chain3(
            x: tcl.Tensor[tcl.f32, [N, C, H, W]],
            wh0: tcl.Tensor[tcl.f32, [K0, C, R0, S0]],
            wl0: tcl.Tensor[tcl.f32, [K0, C, R0, S0]], b0: tcl.Tensor[tcl.f32, [K0]],
            wh1: tcl.Tensor[tcl.f32, [K1, K0, R1, S1]],
            wl1: tcl.Tensor[tcl.f32, [K1, K0, R1, S1]], b1: tcl.Tensor[tcl.f32, [K1]],
            wh2: tcl.Tensor[tcl.f32, [K2, K1, R2, S2]],
            wl2: tcl.Tensor[tcl.f32, [K2, K1, R2, S2]], b2: tcl.Tensor[tcl.f32, [K2]],
            U0: tcl.Axis, V0: tcl.Axis, U1: tcl.Axis, V1: tcl.Axis,
            U2: tcl.Axis, V2: tcl.Axis,
            ph0: tcl.constexpr[int], pw0: tcl.constexpr[int],
            sh0: tcl.constexpr[int], sw0: tcl.constexpr[int],
            ph1: tcl.constexpr[int], pw1: tcl.constexpr[int],
            sh1: tcl.constexpr[int], sw1: tcl.constexpr[int],
            ph2: tcl.constexpr[int], pw2: tcl.constexpr[int],
            sh2: tcl.constexpr[int], sw2: tcl.constexpr[int]
            ) -> tcl.Tensor[tcl.f32, [N, K2, U2, V2]]:
        y0 = compensated_stage(x, wh0, wl0, b0, U0, V0, ph0, pw0, sh0, sw0)
        y1 = compensated_stage(y0, wh1, wl1, b1, U1, V1, ph1, pw1, sh1, sw1)
        y2 = compensated_stage(y1, wh2, wl2, b2, U2, V2, ph2, pw2, sh2, sw2)
        return y2

    return compensated_chain2, compensated_chain3


@lru_cache(maxsize=64)
def _specialize(stages):
    import furiosa.tcl as tcl

    first = stages[0][0]
    bindings = dict(zip(('N', 'C', 'H', 'W'), first, strict=True))
    constexpr = {}
    for i, (_, weight, padding, stride, output) in enumerate(stages):
        bindings.update({f'K{i}': weight[0], f'R{i}': weight[2], f'S{i}': weight[3],
                         f'U{i}': output[2], f'V{i}': output[3]})
        constexpr.update({f'ph{i}': padding[0], f'pw{i}': padding[1],
                          f'sh{i}': stride[0], f'sw{i}': stride[1]})
    return tcl.specialize_kernel(_kernels()[len(stages) - 2], bindings, constexpr=constexpr)


def emit_compensated_chain(stages, *, max_logical_bytes=512 << 20):
    """Emit one callable root and its public eDSL helper definitions; no compile."""
    plan = plan_compensated_chain(stages, max_logical_bytes=max_logical_bytes)
    source = _specialize(plan.stages).dsl
    return CompensatedSource(source, sha256(source.encode()).hexdigest(), plan)


@lru_cache(maxsize=64)
def _module(stages):
    from furiosa.torch import TclModule

    return TclModule(_specialize(stages))


def module(stages, *, max_logical_bytes=512 << 20):
    """One TclModule; parent owns fresh CompileModule, strict settings and trace.

    The in-process cache is keyed by the full normalized semantic signature.
    This does not enable persistent Runnable reuse or change fusion/mesh settings.
    """
    plan = plan_compensated_chain(stages, max_logical_bytes=max_logical_bytes)
    return _module(plan.stages)
