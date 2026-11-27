# Core ATen shared repairs on RNGD

See [the follow-up](FOLLOW_UP.md) for checked int64 input, elementwise gather and
integer prefix scans.

The 136 initially blocked overloads are listed in [the triage table](ATEN_TRIAGE.md).
Priority uses distinct model count and then node count from the seven retained Core ATen
inventories. One family may contain several different failure codes. Shapes passing
a sampled plan or an isolated native FXB do not establish full operator coverage.

The same one-case-per-dtype Core ATen preflight across 192 overloads recorded 136 blocked
before the changes and 135 after them with the default output contract. With explicitly
contiguous outputs, it recorded 131 blocked. This CPU inventory checks FP32, BF16, int64
and bool examples. Cases that expose auxiliary outputs or use external int64 indices
can still fail even when the isolated inference fixtures below pass.

## Accepted fixtures

Torch 2.10.0, Furiosa Torch/TCC 2026.4.0, fxbX 0.10.2. Each accepted case executed five
changed inputs from an exported native FXB, with CPU fallback disabled. CPU comparison
used exact tolerances outside BatchNorm. Profiler traces attributed every planned
compute graph to NPU tasks with zero CPU routes.

| Rule | Cases | Host | Verified contract |
|---|---:|---|---|
| Static view outputs and multi-axis squeeze | 5 | 25 | FP32 expand and step-3 slice, BF16 select and permute with explicit contiguous output, BF16 multi-axis squeeze with a numeric consumer |
| Embedding and axis-zero index select | 4 | 25 | FP32/BF16 tables use an exclusive, exact int32-to-int64 widening's original int32 source. The consumer rejected negative, upper-bound and INT32_MAX indices in all four cases. |
| Inclusive scalar predicates | 2 | 5 | FP32/BF16 less-or-equal and greater-or-equal with a numeric masked-fill consumer, including NaN, infinities, signed zero and matching thresholds |
| Eval BatchNorm | 3 | 25 | Rank 2/4 FP32 with the explicit false training flag, rank 3 BF16 with immutable running statistics; only the value output escapes. The maximum absolute error was 4.77e-7. |
| Eval native dropout | 2 | 5 | FP32/BF16 value output with an unused mask; copy semantics are preserved. |

The view rule is opt-in for externally visible outputs under `output_layout='contiguous'`.
It preserves values and deliberately materializes dense storage. The default `preserve`
policy still enforces the original layout. The preflight probe's FP32 and BF16 examples
for expand, select, slice, permute and squeeze all passed in contiguous-output mode.

The lookup rule does not change the external dtype. It removes only a widening whose
sole consumer accepts the exact same signed values and still checks the legal row range.
Direct external int64 indices, general tensor gather, and advanced negative indexing
remain separate contracts.

The tested native tensor-to-tensor comparison was rejected at TCL-to-DFG. Direct `<=`
and `>=` with immediates compiled but selected the wrong row for NaN. The accepted scalar
implementation combines an ordered strict comparison and equality. Bool output ABI and
tensor-to-tensor predicates remain unqualified. The same-shape FP32 minimal graph
was also rejected at TCL-to-DFG for the three tested conditions, isolating the
failure from the broadcast geometry.

Eval BatchNorm reuses the established affine decomposition for dense rank 2–4,
removing a schema-only mutation when `training=False` and auxiliary outputs are
unobserved. It preserves the original training and observable state guards.
The rank-5 experiment was not accepted into the rule. For FP32 BatchNorm the
CPU/NPU comparison used `atol=2e-6, rtol=2e-6`, and for BF16 `atol=2e-6, rtol=1/128`,
matching the existing vision fixtures.

Dynamic FP32 cumsum remains a separate numerical contract. The prior small
[scan tests](../numerical-families-20261111/prefix-scan/README.md) recorded
cancellation/overflow errors in the short native candidates, and the exact
software accumulator incurred 898 dispatches for the tested 64-element scan.

```bash
python tests/hardware/probe_core_aten_families.py --family layout --out /new/layout
python tests/hardware/probe_core_aten_families.py --family lookup --out /new/lookup
python tests/hardware/probe_core_aten_families.py --family mask --out /new/mask
python tests/hardware/probe_core_aten_families.py --family norm --out /new/norm
python tests/hardware/probe_core_aten_families.py --family dropout --out /new/dropout
```
