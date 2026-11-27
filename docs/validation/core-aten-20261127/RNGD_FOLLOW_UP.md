# Core ATen follow-up on RNGD

Hosts 3 and 5 ran Torch 2.10.0 and Furiosa SDK 2026.4.0. The native-FXB
acceptance suite passed 120 distinct fixtures and 600 changed-input requests.
Every accepted fixture had official NPU task evidence for all expected compute
graphs, and no SDK CPU fallback. Twelve invalid lookup requests were rejected
before the device call. Maximum absolute difference was 3.81e-6 in FP32 and
0.00390625 in BF16. The BF16 maximum was in adaptive 3D average pooling.
The local regression suite passed 151 tests and 186 subtests, with two optional
SDK checks skipped on the local host.

The [overload ledger](REMAINING_COVERAGE.md) assigns all 111 prior
blockers to shared causes using the original seven-model frequency counts.
The same CPU probe now records 64 wholly blocked by the default output policy
and 58 with explicit contiguous outputs. An admitted CPU sample records plan
construction. The table below records separately qualified NPU cases.

| Family | Qualified hardware cases | Checked contract |
|---|---:|---|
| Static views | 5 | Expand, select, stepped slice and permute with explicit contiguous output, and squeeze followed by a value consumer |
| Checked lookup | 6 | FP32 and BF16 tables, rank 1–3, selected axes and duplicate picks, rejected out-of-range values, int32 or checked int64 IDs |
| Logic and boolean reduction | 18 | Bool, FP32 and BF16 logical operations, broadcast, whole/dimension/multi-dimension any, NaN and signed zero |
| Boolean bitwise operations | 6 | And/or/xor with tensor or boolean scalar operands |
| Padding | 12 | Reflection and replication padding along one to three spatial axes, including negative crops |
| Average pooling | 11 | Static uniform adaptive 1D/3D windows, regular 1D–3D windows and fixed-divisor padded 2D windows |
| Normalization and constants | 9 | Native LayerNorm values and statistics, FP32 GroupNorm, eval Dropout including the visible mask, and functional scalar fill |
| Scalar reductions | 4 | Mean and sum over all axes with rank-zero tensor output |
| Floating rounding | 8 | Ceil, floor, nearest-even round and truncation, both dtypes, subnormals and signed zero |
| Floating pointwise | 20 | Seven unary functions plus maximum, minimum and clamp with tensor bounds |
| Floating logarithms | 6 | Log, log2 and log10, domain edges, infinities, NaNs and subnormals |
| Scalar and truncating division | 6 | Exact power-of-two scalar division and FP32 scalar/tensor truncating division |
| Contraction and distance | 9 | Addmm vector/tensor bias and coefficients, beta=0 with NaN bias, and bounded direct FP32 Euclidean distance |

The lookup code shares the existing checked index range and flat gather.
Static padding and average pooling use the same bit-preserving gather transport.
Pooling builds a single gather/reduction EDF for unpadded windows. For a fixed
divisor, explicit zero padding uses the existing padding boundary. The first
combined padded candidate failed SDK lowering with inconsistent tensor group
offsets. Separating the padding passed in both dtypes. Native LayerNorm and
GroupNorm retain their statistical results. The eval Dropout mask and Fill
value are compile-time constants, with device execution confirmed for their
enclosing FXB fixtures. The bitwise float helper preserves the original
sign on rounded zeros and handles logarithm subnormals before calling the VE.

## Remaining constraints observed in small reproductions

- PyTorch views that expose noncontiguous output strides are still guarded by
  the default package boundary. Explicit contiguous output preserves the
  values in the tested view cases. An escaping alias or stride needs a distinct
  execution contract.
- Both eval BatchNorm overloads already support value-only inference. Their
  complete tuple has two zero-length tensors. The SDK rejected the standalone
  empty EDF at DFG-to-primitive lowering. Nonempty scalar tensors now pass.
- Dynamic FP32 cumsum passed ordinary finite SDK inputs, but the controlled
  cancellation and overflow probe still disagreed with four of eight Torch
  prefixes. The existing explicit int32 route stays qualified.
  See the [scan receipt](FOLLOW_UP.md#prefix-scans).
- SDK `topk` produced 14 of 16 values outside the frozen FP32 tolerance in
  the small comparison. General max/argmax and indexed scatter require exact
  index output, tie or duplicate handling, and stronger range contracts in FXB.
  An SDK scatter smoke passed on distinct positions.
- `nonzero` requires a data-dependent output shape. Stochastic constructors
  need a runtime RNG contract. Mutations and Python scalar results need separate
  output handling. The int64 bitwise probes could not preserve the 64-bit
  payload through the public TCL reshape/transmute route.
- Some official SDK paths passed ordinary finite inputs, including `log1p`
  and `expm1`. Their direct TCL forms were rejected. Most remaining inverse
  trigonometric, hyperbolic and remainder overloads still need a suitable
  lowering and numerical boundary tests.
- Nonuniform adaptive pooling and padded windows whose divisor changes with
  position are still guarded. Regular BF16 3D average pooling lacked a Torch
  2.10 CPU reference. The existing last-axis BF16 log-softmax quarantine stays
  in place.

## Reproduce

Run the small checks in the SDK environment with the compatible fxbX consumer.

```bash
python -m tplmachine.research.core_aten probe --out /new/core-aten
python -m tplmachine.research.core_aten probe --output-layout contiguous --out /new/core-aten-contiguous
python tests/hardware/probe_core_aten_families.py --family layout --out /new/layout
python tests/hardware/probe_core_aten_extended.py --family lookup --out /new/lookup
python tests/hardware/probe_core_aten_extended.py --family logic --dtype bool --out /new/logic-bool
python tests/hardware/probe_core_aten_extended.py --family vision --out /new/average-pool
python tests/hardware/probe_core_aten_extended.py --family rounding --out /new/rounding
python tests/hardware/probe_core_aten_extended.py --family log --out /new/logarithms
```

The extended probe also accepts `divide`, `division-mode`, `distance`, `affine`,
`constant`, `norm`, `reduction`, `pointwise`, `bitwise`, `extrema` and `border`.
Use `--dtype bool` for the bitwise cases. The reported device measurements
apply to these small graphs.
