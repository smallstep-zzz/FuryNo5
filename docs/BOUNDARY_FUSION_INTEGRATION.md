# Measured boundary fusion integration — 2026-11-09

TCLMachine 0.4 adds opt-in `tclmachine.plan_regions(graph, cost_book)` and
`tclmachine.packed_mlp_region(hidden, intermediate, blocks=2)`. Existing serving
plans are unchanged. The core has no Playground dependency. Plans are proposals,
not executable promotion; model adjacency, memory and integration still need validation.

## Actual RNGD evidence

SDK 2026.4, BF16 inputs/output, FP32 contraction accumulation, fusion8, Single mesh,
CPU fallback disabled. Three closed, synthetic two-block gated MLPs with independent
weights passed CPU numerical and official NPU trace checks after core integration.
Shapes (rows, hidden, intermediate): (1,128,256), (16,128,256), (1,1024,4096).
Official whole-region Torch compilation reduced latency by 43.74%, 44.86%, 36.47%
against synchronized split calls; against the stronger deferred-sync split control
by 17.00%, 18.74%, 6.36%. Thirty rotated blocks of 256 calls; preparation, compilation,
profiling, admission waits and CPU copies excluded. This is not full-model speedup.
Custom TCL did not consistently beat the whole-region official compiler, so retain
that official path. Do not replace model layers purely because configuration matches.

## Historical librarian results and changes

The previous compiler-cycle prior was already registered: 7,705 accepted observations,
107 model IDs, held-out log-error 0.408 vs constant 1.207. This is a compiler-cost
surrogate, not a measured latency predictor. Preserve its source data and receipts.
Explicit SiLU configurations now also generate config-sized two-block region examples;
their multi-contraction costs are excluded from the single-mm surrogate and training
identity. Missing costs stay unknown. Existing mm cache identities are preserved.

A historical [17,2048,256] EDF has exact CPU-reference output but only host profiler
events, even after five warmups and three separate traces. It remains trace_evidence
unknown, not NPU success. Warmup is now explicit but does not resolve that case.
Estimator tactic gaps are not proof of unsupported NPU operations. Extractor gaps
must be repaired from documented config semantics, never model-name substitutions.

Reproduce: `python -m unittest discover -s tests -q`; on the matching SDK,
`python -m optimization_playground.boundary_fusion --output NEW_REPORT_DIRECTORY`.
Per-case fresh processes isolate SDK trace state. Raw traces and executable artifacts
remain on the server under reports/boundary-core-20261109; Git stores small summaries.
