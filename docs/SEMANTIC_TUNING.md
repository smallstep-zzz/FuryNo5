# Semantic region tuning, not another device compiler

FuryNo5 keeps Furiosa's compiler responsible for instruction selection, tiling,
layout, physical memory planning and scheduling. It explores **what computation
and boundaries to hand to that compiler**. No-change is a valid winning choice.

## Adoption decisions

| Mechanism | Decision and implemented boundary |
|---|---|
| Existing `contracts.Registry` | KEEP immutable multi-implementation entries, exact conditions, correctness gate; add semantic keys/snapshots without a second registry |
| Existing typed FX capture / L2 rules | KEEP conservative MLP and Conv-BN-ReLU recognition, original graph, packed/folded and partitioned alternatives |
| TVM MetaSchedule | ADOPT bounded candidates, cost shortlist, independent runner/evidence feedback; no TVM dependency or duplicate tile scheduler |
| TensorRT timing cache | ADOPT environment-bound retained measurements; never trust a prediction as runtime acceptance |
| Existing measured selector / prepared runtime | KEEP numerical+trace admission, exact artifact/weight/fixture binding, minimum gain, frozen serving |
| Equality saturation | KEEP legacy default. A separate Playground MLP e-graph experiment found no extra gain; full e-graphs remain deferred. See [comparison](BOUNDED_EGRAPH.md). BF16 reassociation, alias/mutation and state are not automatically equivalent |
| New kernel registration | ADOPT affected-contract retune requests, preserving old evidence and deployed choices |

Furiosa [2026.3 release notes](https://developer.furiosa.ai/v2026.5.0b0/en/whatsnew/release-2026.3.0.html)
explicitly assign tiling/scheduling/fusion/hardware mapping to the compiler.
[MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html)
separates search, builder, runner, database and cost model;
[TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html)
warns that incompatible timing caches may select inappropriate tactics.
[PyTorch export](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/export.html)
provides graph representations/decomposition boundaries;
[TENSAT](https://arxiv.org/abs/2101.01332) motivates bounded alternative graphs,
not an RNGD speedup claim. Installed SDK 2026.4 APIs remain authoritative; newer
website TCL syntax is not copied into older installed code.

## Improvement and serving are different operations

**Improvement** (`research.pipeline.run_queries`, default `mode='improvement'`):
1. Capture a trusted graph/typed region before destroying high-level structure.
2. Keep unmodified whole-region baseline, public SDK route first. Preserve exact
   shape, strides, bias/rounding, dtype, state, alias and mutation contracts.
3. `candidate_estimates[query_id]` optionally shortlists typed plans. Always keep
   baseline; reserve a slot for an unestimated candidate. Unknown remains unknown.
   Default collection remains seeded stratified sampling to avoid cost-biased data.
   Surrogate hints carry `explore=True`; an uncertain estimate can receive the
   exploration slot even when its predicted cost is poor. The slot is bounded,
   not a confidence guarantee or exhaustive search.
4. Parallel CPU preparation is bounded by effective CPU/RAM allocation; serialize
   NPU access. Performance labels require an idle CPU compile/training window.
5. Independently verify oracle, official NPU trace and artifacts. Existing
   `select_measured_plan` alone may choose an admitted measured candidate; a cost
   ranking cannot deploy it. Repeated whole-region/model checks can veto a gain.
6. Keep immutable evidence and a sealed decision. Record failures by reusable cause.
   Train compiler-cost surrogates only on official observations, hardware predictors
   only on accepted hardware labels. Never train on a predictor's own output.

**Serving**: `tclmachine.load_plan` / `research.selected_runtime.prepare_selected`
loads a sealed decision once and checks its environment/artifacts and input ABI.
Its call path has no search, compilation or training. Changed inputs require a
new offline decision; do not silently fall back to CPU. `run_queries(...,
{'mode': 'serving'})` fails before creating a workspace. Improvement here does
not mean training the original deep-learning model's weights.

## Mechanical APIs

```python
from tplmachine.research.tuning import (
    aten_contract, registry_snapshot, retune_requests, cost_hint,
)

# candidate = plan_aten_call(...) or lower_aten_node(...), already guarded.
contract = aten_contract(candidate)
# mm/matmul(2D), bmm/matmul(3D) share semantic keys only within validated rules.
# linear keeps transposed weight ABI and FP32 bias-before-BF16 rounding.
before = registry_snapshot(registry, [contract], compiler, environment)
registry.register(correctness_validated_bundle)  # immutable new implementation ID
now = registry_snapshot(registry, [contract], compiler, environment)
requests = retune_requests(before, now)
```

Snapshots contain matching implementation hashes, not performance promotions.
SDK/compiler/device/fusion/precision changes invalidate affected environment
choices. Save/acknowledge a snapshot only after its queued comparisons finish;
failed requests remain retryable. Unchanged snapshots yield no work. Removed
implementations also trigger retuning. New entries never mutate frozen serving
plans. Region keys may be reused across models, but executable weight/fixture
bindings in `selection.py` MUST NOT be stripped to obtain a cache hit.

For whole graphs use the existing typed contract rather than pretending all graph
structures are canonical ATen aliases. There is no unrestricted algebraic graph
canonicalizer or automatic promotion of a previously unseen kernel family.
`SchedulePlan` is a retained API name: its split/pack/partition alternatives alter
the submitted graph, not the compiler's physical instruction/tile schedule.
Direct `aten_runtime` dispatch remains finite; registry lookup alone does not
install arbitrary user source into the PyTorch dispatcher. That requires a separate
guarded adapter and the same execution acceptance gates.

```python
from dataclasses import asdict
from tplmachine.io import digest
from tplmachine.research.backend import scope
from tplmachine.research.rules import propose

expected = scope(protocol)
# For each exact generated candidate source, use existing CostEstimator.evaluate.
# A matrix-only estimate must not stand in for an entire fused MLP.
hint = cost_hint(plan, estimator_result, expected)
estimates = {} if hint is None else {digest(asdict(plan)): hint}
config = {'mode': 'improvement', 'candidates_per_query': 3,
          'candidate_estimates': {query['query_id']: estimates}}
# run_queries([query], output, config) -> existing admission -> measured selector.
```

Do not mix units or estimator sources in one ranked shortlist (rejected explicitly).
Leave unavailable/incomparable candidates unestimated for exploration, or run a
separate budgeted comparison. Official estimates and compatible surrogate fallback
are available through `CostEstimator`; no automatic costly estimator sweep is
added to serving or to every collection task. `candidate_plans` remains an exact
failure-reproduction override and may intentionally omit baseline; it is mutually
exclusive with cost shortlisting, and is not an optimization promotion.

## Validation

```
python -m unittest tests.test_semantic_tuning tests.test_contract_delivery \
  tests.test_repair_selection tests.test_selection tests.test_selected_runtime
# Installed RNGD SDK Python, canonical NPU lease; isolate CPU collection first:
python tests/validate_selected_runtime.py --output NEW_REPORT \
  --prepared-run MATCHING_PREPARED_MEASUREMENTS --semantic-policy
```

The hardware runner reuses admitted compiled artifacts rather than recompiling
known successes. It registers three measured region implementations, compresses
the comparison to baseline + one unknown candidate, seals selection, then performs
fresh two-block BF16 numerical checks, official per-program traces and 30 paired
repeat blocks. This validates small complete-model composition, not full Qwen or
universal ATen support. See [the retained result](validation/semantic-tuning-20261108/RESULTS.md).

For dense rank-2 FP32 layout recipes, the tuner can propose
`block_prefix_gather` for an aligned rectangular prefix crop. It gathers
whole 128-element blocks instead of materializing a strided slice.
Only unit strides, zero offsets, and a single bounded slice per axis
are eligible. Existing isolated numerical, ABI and trace checks and the
whole-artifact benchmark still determine promotion.

In the RF-DETR Seg Nano validation, the two isolated block crops went
from roughly 1.6–1.7 ms to 25 µs each. Replacing both EDFs improved warm
batch-one box, logit and mask tensor throughput from 0.424 to 0.690 FPS
on the same RNGD in an A/B/B/A run (eight frames per package after warmup).
All 42,199 execution steps retained official NPU task evidence and no
model CPU routes were observed. This is a candidate improvement; it
does not meet the 120-FPS acceptance floor.
