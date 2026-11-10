# Common ATen rule families — 2026-11-10

A rule family specializes metadata into TCL/EDF for an exact ABI. It is not a
promise that an arbitrary new dtype, shape or device works without compilation.
No model-name exceptions or automatic BF16 downcasts are used.

## Implemented

- Add, subtract, multiply, negate and ReLU: positive static rank 1–5,
  dense BF16/FP32 tensors, right-aligned singleton broadcasting.
- BF16/FP32 mixed tensor arithmetic produces FP32. Unsupported integer, scalar,
  empty, symbolic, noncontiguous or non-default-alpha contracts fail explicitly.
- Existing same-shape BF16 2D/3D add/ReLU and closed-region fusion are preserved.
- Both single-EDF export and multi-region execution-plan export use the common
  generator. Exact shape/dtype/stride, attributes, source and SDK/compiler keys
  reuse compiled EDFs under the existing process lock. No LLM per shape.
- Each execution-plan capture writes `operator-inventory.json`. The catalog
  separates generatable rules, existing families requiring validation, missing
  implementation candidates, functionalization and backward scope exclusion.
  Missing rules never imply a hardware limitation. Inventory alone certifies no
  NPU execution. Backward is excluded from this inference product, not declared
  impossible on RNGD. Native torch.library contraction-only preparation remains
  narrower; this does not install a universal eager ATen/PrivateUse1 fallback.
- `CostEstimator.recommend([{id, source}, ...])` ranks bounded alternatives using
  the existing official-first, scoped learned-fallback estimator. Unknown costs
  are deferred, failed candidates isolated, units remain estimated cycles.
  Recommendations cannot activate execution or establish a measured speedup.

## Verification

Server5 SDK2026.4, fusion8/Single; no SDK changes. Six representative cases
passed the complete capture → generated EDF → native FXB → reload → NPU path:
BF16 trailing-vector add, internal-singleton 4D add, FP32 broadcast subtraction,
mixed BF16/FP32 multiplication, FP32 negate, 4D BF16 ReLU. Each used five changed
inputs, exact CPU-reference comparisons and correlated official NPU Task traces;
no SDK CPU execution route was observed. An independently staged planner also
passed the same six NPU cases in 44.63 seconds. An exact-signature repeat
reused 1/1 EDF kernels; capture + preflight + cache lookup + FXB packaging took
0.25 seconds (not NPU inference time). This is six graphs, not a graph count
inferred from physical Task records. Automatic suite wall time: 45.65 seconds;
this is feature acceptance, not model inference latency or optimization gain.

Release-isolated producer/capture/catalog suite: 26 passed.
CPU tests compare 256 shape/dtype combinations against PyTorch, including
rejections. Server5 focused producer/capture/catalog suite: 30 passed. Server25
isolated CPU rule suite: 3 passed; its occupied NPU/server were untouched.
Evidence: `docs/validation/pointwise-{family,auto}-20261110.json`.
Reproduce on the matching server environment:

```bash
python tests/hardware/probe_pointwise_family.py --out /path/to/new-directory
```

## Bounded rollout rather than Cartesian enumeration

1. Smoke-test each semantic family, then representative rank/dtype/broadcast
   classes; include odd dimensions and boundary layouts when extending scope.
2. Use cheap metadata/property checks for many combinations. Spend NPU compile
   and numerical checks on representative easy/medium/difficult cases.
3. Run real-model captures and aggregate gaps by operator + failed condition.
   Prioritize by observed occurrence/model coverage, not total Torch API count.
4. Fix one shared rule per cause, regenerate affected samples, then retry only
   affected models. An unexpected local failure must not stop peer cases.
5. Performance estimates shortlist candidates. Exact numerical, ABI and NPU
   evidence are still required; do not claim a speedup from estimates alone.

Remaining: integer precision contracts, scalar overloads, dynamic shapes,
reductions/norm/attention and convolution families have separate obligations.
JEV-9B's model-state memory gate and full-model execution are not fixed or
validated by these pointwise results. No full JEV run was performed here.

References: PyTorch `torch.add` and broadcasting semantics; installed SDK public
TCL output (`tk.Elementwise` for broadcasting, not Interleaving). Current
upstream Rust preview changes are not assumed compatible with SDK2026.4.

- https://docs.pytorch.org/docs/stable/generated/torch.add.html
- https://docs.pytorch.org/docs/stable/notes/broadcasting.html
