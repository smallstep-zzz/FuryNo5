# Core ATen shared repairs on RNGD

The 136 initially blocked overloads are listed in [the triage table](ATEN_TRIAGE.md).
Priority uses distinct model count and then node count from the seven retained Core ATen
inventories. One family may contain several different failure codes. Shapes passing
a sampled plan or an isolated native FXB do not establish full operator coverage.

## Accepted fixtures

Torch 2.10.0, Furiosa Torch/TCC 2026.4.0, fxbX 0.10.2. Each accepted case executed five
changed inputs from an exported native FXB, with CPU fallback disabled. CPU comparison
used exact tolerances and profiler traces attributed every planned compute graph to NPU
tasks. For these cases the observed maximum absolute error was zero, with zero CPU routes.

| Rule | Cases | Host | Verified contract |
|---|---:|---|---|
| Static view outputs and multi-axis squeeze | 5 | 25 | FP32 expand and step-3 slice, BF16 select and permute with explicit contiguous output, BF16 multi-axis squeeze with a numeric consumer |
| Embedding and axis-zero index select | 4 | 25 | FP32/BF16 tables use an exclusive, exact int32-to-int64 widening's original int32 source. The consumer rejected negative, upper-bound and INT32_MAX indices in all four cases. |
| Inclusive scalar predicates | 2 | 5 | FP32/BF16 less-or-equal and greater-or-equal with a numeric masked-fill consumer, including NaN, infinities, signed zero and matching thresholds |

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
tensor-to-tensor predicates remain unqualified.

```bash
python tests/hardware/probe_core_aten_families.py --family layout --out /new/layout
python tests/hardware/probe_core_aten_families.py --family lookup --out /new/lookup
python tests/hardware/probe_core_aten_families.py --family mask --out /new/mask
```
