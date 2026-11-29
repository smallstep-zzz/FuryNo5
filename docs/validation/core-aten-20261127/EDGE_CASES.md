# Core ATen layout, predicate and normalization checks

RNGD checks used hosts 3 and 5 with Torch 2.10.0 and Furiosa SDK 2026.4.0.
Each of the 26 accepted fixtures compared five changed inputs through a packaged native FXB
and confirmed its compute in official NPU trace events with CPU fallback disabled.

The same CPU preflight across 192 Core ATen overloads reports 111 blocked with
the default boundary policy and 105 with explicit contiguous outputs. The
preceding pass reported 132 and 128, respectively. These counts describe
sampled admission to the execution planner.

## Predicates and selection

The SDK's boolean ABI works on the device. Explicitly encode the result as an
i8 zero or one and reinterpret it as a boolean. For incoming booleans, read
the byte representation and normalize nonzero to true. The same mask
generator handles standalone comparisons, logical operations, IEEE NaN and
infinity classification, and `where` with equal-shape payloads. It also lets
a predicate returned to the caller feed a numeric mask without changing dtype.

Cross-broadcast comparisons reuse two explicit dense layout copies across
comparisons with the same inputs and extent. The already-qualified ordered
comparison receives the full geometry. Two small NPU cases per floating dtype
passed exactly for `masked_fill` and `where`. The retained single-kernel route
had wrong values and took more than 17 minutes in an earlier trial.

## Static layout

`flip`, `diagonal` and bounded `as_strided` share an affine address map and
the existing bitwise scalar gather. Static signed strides and offsets are
proved in range before emitting a kernel. View outputs preserve the existing
policy and require explicit contiguous output when the visible stride would
otherwise change. A zero-offset dense source is required for `as_strided`.

The retained `repeat` OpInfo case selects a repetition of zero and returns an
empty tensor. Separate nonempty FP32 and BF16 repeats passed. Empty outputs still
require an execution ABI with zero-sized tensors.

## Log-softmax

FP32 first/last axes and BF16 non-last-axis log-softmax passed the numerical
gate. The BF16 last-axis test had an absolute difference of 0.0029296875 near
zero after testing explicit intermediate rounding. This path stays outside
the qualified rule. PyTorch's last-axis CPU implementation stores the sum and
its logarithm in the input scalar type.
[PyTorch CPU implementation](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cpu/LogSoftmaxKernelImpl.h#L37-L91)

## Adaptive average pooling

The public and internal ATen overloads reuse the mean rule for dense NCHW
inputs with divisible spatial dimensions. Two short FP32 reductions preserve
the uniform window geometry without a rank-five multi-axis reduction. The
output is converted to the input dtype after both reductions. Global and
non-global FP32/BF16 cases passed on host 3. FP32 maximum absolute error was
1.19e-7, and the BF16 outputs matched exactly.

Dynamic FP32 `cumsum`, empty outputs and general overlapping pooling windows
remain open. See the [preceding scan evidence](FOLLOW_UP.md#prefix-scans).

## Reproduce

```bash
python tests/hardware/probe_core_aten_families.py --family bool-boundary --out /new/bool
python tests/hardware/probe_core_aten_families.py --family cross-selection --out /new/selection
python tests/hardware/probe_core_aten_families.py --family affine-layout --out /new/layout
python tests/hardware/probe_core_aten_families.py --family log-softmax --out /new/log-softmax
python tests/hardware/probe_core_aten_families.py --family adaptive-pool --out /new/pool
```
