# Core ATen lookup, comparison and scan follow-up

The [next pass](EDGE_CASES.md) qualifies native boolean boundaries and the
staged cross-broadcast comparison path.

The repeated Core ATen CPU preflight on Torch 2.10.0 and the same 192 overloads
now reports 132 blocked with its default output layout and 128 with explicitly
contiguous output, down from 135 and 131 in the preceding repair. The same four
dtype samples were used. This preflight does not compile kernels or run on the
device.

## Checked external lookup

The public CPU input remains int64 for eligible, dense inputs used exclusively
by the lookup. Renegade SDK 2026.4.0 rejected the direct i64-to-i32 EDF cast and
an i64-to-pair-of-i32 reinterpretation. The executable plan therefore declares
the physical i32 and the logical int64 entry types under schema v3. The consumer
checks a private host snapshot at its original width before casting and
uploading. Older consumers reject the new plan schema. FuryNo5 checks for the
consumer's advertised capability before generating the new contract. See
[fxbX PR #31](https://github.com/smallstep-zzz/fxbX/pull/31).

On host 5, FP32 and BF16 embedding and axis-zero index_select each passed five
changed inputs with exact results. Each rejected five invalid tensors, including
int64 extrema and `2**32 + 1`, whose truncated int32 value would be a valid row.
On host 3, two single-axis advanced indexing cases covered positive and negative
indices on a rank-two table. The EDF normalizes negatives after the host checks
the range `[-rows, rows)`. `gather`, embedding and index_select still reject
negative indices under their own PyTorch semantics.

## Elementwise gather

Per-element indices, a smaller non-gather dimension and a negative ATen axis are
supported for dense FP32 and BF16. The existing row-broadcast pattern keeps its
specialized gather. The general route builds exact linear indices from the
static strides, then uses the SDK's row gather with a payload axis. The first
candidate computed the wrong offsets on non-unit strides because it used a
fixed-point multiplier. The replacement uses integer multiplication on checked
indices. The general route has a 64 MiB limit for its padded row buffers.

On host 3, seven cases covered rank 1–5, first, middle and last axes, genuine
elementwise indices, the row specialization, and widening already-safe int32
indices. The test compared numeric values with Torch and checked the result
bits against an integer view of the original payload. Torch CPU's BF16 gather
canonicalized a custom NaN payload while the device preserved the input bits.
Both returned NaN. The check also covers signed zero and infinities.

## Tensor comparisons used as masks

On host 3, all six comparisons passed exactly with FP32 and BF16 for matching
shapes and one-sided broadcasting into a numeric masked-fill result. The
implementation builds signed order keys from the input bits, treats both zeros
as equal, tracks NaN separately and compares the sign and zero of a saturating
subtraction. The tests include infinities and subnormals. The official SDK
graph for a small FP32 masked less-or-equal produced 12 wrong positions out
of 32 on the special-value probe. Dynamic standalone bool outputs and
cross-broadcasting where both inputs expand remain outside the qualified rule.

## Prefix scans

Explicit int32 input and output use two native scans on 16-bit limbs. Their
running sums fit signed int32 within the validated shape budget. Recombination
preserves PyTorch's modulo-2**32 output, including overflow and underflow.
Host 3 tests passed on a vector, both axes of a matrix and a 129-element axis.

Dynamic FP32 cumsum remains unqualified. The official SDK graph produced four
wrong prefixes out of eight in cancellation and overflow-recovery controls.
The exact software FP64 implementation remains in research because of its high
dispatch cost. Default int32-to-int64 promotion also remains outside this rule.

## Reproduce

Use the compatible fxbX branch, Torch 2.10.0 and Furiosa SDK 2026.4.0.
All 21 supported fixtures use the native FXB packager and loader. Each executed
five changed inputs with zero profiler CPU fallback.

```bash
python tests/hardware/probe_core_aten_families.py --family external-lookup --out /new/lookup
python tests/hardware/probe_core_aten_families.py --family advanced-lookup --out /new/index
python tests/hardware/probe_core_aten_families.py --family gather --out /new/gather
python tests/hardware/probe_core_aten_families.py --family tensor-mask --out /new/mask
python tests/hardware/probe_core_aten_families.py --family cumsum --out /new/cumsum
```
