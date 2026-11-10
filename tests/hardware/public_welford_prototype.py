"""CPU diagnostic: public PyTorch AVX2 BF16 row moments, never an NPU route.

Derived from PyTorch v2.10.0 aten/src/ATen/native/cpu/moments_utils.h.
FP32 statistics are exposed for diagnosis; this is not the native BF16 stats ABI.
"""
import math
import torch


def public_welford_bf16(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    """Reproduce one public host algorithm at static BF16 normalized dimensions."""
    normalized_shape = tuple(normalized_shape)
    if x.dtype != torch.bfloat16 or not normalized_shape or tuple(x.shape[-len(normalized_shape):]) != normalized_shape:
        raise ValueError('prototype requires matching static BF16 normalized dimensions')
    width = math.prod(normalized_shape)
    if width < 1:
        raise ValueError('prototype requires a nonempty normalized row')
    source = x.contiguous().float().reshape(-1, width)
    rows = source.shape[0]
    vectors = width // 16
    chunks = (vectors + 15) // 16
    depth = (chunks - 1).bit_length() if chunks else 0
    zero = source.new_zeros((rows, 8))
    stacks = [(0, zero, zero) for _ in range(max(depth, 1))]

    def merge_vectors(a, b):
        count, mean, m2 = a
        extra, other_mean, other_m2 = b
        total = count + extra
        delta = other_mean - mean
        scaled_delta = delta * (extra / total if total else 0)
        return total, mean + scaled_delta, torch.addcmul(m2 + other_m2, delta * count, scaled_delta)

    for chunk in range(chunks):
        size = min(16, vectors - chunk * 16)
        values = source[:, chunk * 256:chunk * 256 + size * 16].reshape(rows, size, 2, 8)
        mean = source.new_zeros((rows, 2, 8))
        m2 = torch.zeros_like(mean)
        for j in range(size):
            value = values[:, j]
            delta = value - mean
            mean = torch.addcmul(mean, delta, torch.full_like(mean, 1 / (j + 1)))
            m2 = torch.addcmul(m2, delta, value - mean)
        for half in (0, 1):
            stacks[0] = merge_vectors(stacks[0], (size, mean[:, half], m2[:, half]))
        mask = chunk + 1
        level = 1
        while level < depth and mask & 1 == 0:
            stacks[level] = merge_vectors(stacks[level], stacks[level - 1])
            stacks[level - 1] = (0, zero, zero)
            level += 1
            mask >>= 1
    for level in range(1, depth):
        stacks[0] = merge_vectors(stacks[0], stacks[level])

    count = 0
    mean = source.new_zeros((rows,))
    m2 = torch.zeros_like(mean)
    for j in range(vectors * 16, width):
        value = source[:, j]
        delta = value - mean
        count += 1
        mean = mean + delta / torch.full_like(mean, count)
        m2 = torch.addcmul(m2, delta, value - mean)
    _, lane_mean, lane_m2 = stacks[0]
    extra = vectors * 2
    for lane in range(8):
        total = count + extra
        coefficient = torch.full_like(mean, extra / total if total else 0)
        delta = lane_mean[:, lane] - mean
        mean = torch.addcmul(mean, coefficient, delta)
        correction = torch.addcmul(lane_m2[:, lane], delta * delta * coefficient, torch.full_like(mean, count))
        m2 = m2 + correction
        count = total
    variance = m2 / torch.full_like(m2, width)
    mean = mean.reshape(rows, 1)
    rstd = torch.rsqrt(variance.reshape(rows, 1) + eps)
    result = torch.addcmul(-rstd * mean, source, rstd)
    if weight is not None:
        beta = torch.zeros_like(weight).float() if bias is None else bias.float()
        result = torch.addcmul(beta.reshape(1, width), result, weight.float().reshape(1, width))
    elif bias is not None:
        result = result + bias.float().reshape(1, width)
    stats_shape = (*x.shape[:-len(normalized_shape)], *((1,) * len(normalized_shape)))
    return result.to(x.dtype).reshape(x.shape).contiguous(), mean.reshape(stats_shape), rstd.reshape(stats_shape)
