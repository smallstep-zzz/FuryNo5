# Bounded e-graph experiment for gated MLP

**e-graph = equivalence graph.** An e-class groups equivalent expressions; hash
consing shares identical e-nodes, union records equivalence, and rebuild restores
congruence in parent expressions. See the [egg background tutorial](https://github.com/egraphs-good/egg/blob/main/src/tutorials/_01_background.rs)
and [TENSAT paper](https://arxiv.org/abs/2101.01332). Their published speedups are
not claims about RNGD or this implementation.

## Experiment boundary

`research.mlp_egraph` implements a small union-find/hash-consed e-graph with
congruence rebuild, no new third-party dependency. It operates on one existing
**typed stateless gated-MLP contract**, not arbitrary FX graphs. Input/projection,
SiLU FP32→BF16, BF16 product and output projection remain explicit semantic nodes.

Guarded rewrite families:

- Separate projection pair ↔ packed projection with split BF16 outputs.
- Whole output projection ↔ concatenated independent output-row projections
  (2 or 4 parts). The reduction dimension is never split/reassociated.
- Inline region ↔ existing three-stage execution-boundary annotation.

The e-graph shares child e-classes and extracts composed choices; duplicate
annotations that lower to the same split-output DAG are removed. Default limits:
64 e-nodes, 4 iterations, 20ms rewrite budget, at most8 extracted plans, rows≤32,
BF16 contiguous inputs, hidden×intermediate≤1,048,576, stateless/no mutation.
The measured test used13 e-nodes. No associativity/distributivity, approximation,
activation replacement, KV-state rewriting, or compiler physical scheduling rule
is admitted. Fixed logical rounding boundaries are preserved; separately compiled
NPU programs still require tolerance-based numerical acceptance.

Baseline always occupies the first slot. Remaining extraction order uses
submission count, source operation count and concat bytes: a **structural
heuristic**, not an official latency prediction. The existing measured selector
and independent full-model acceptance remain mandatory. Serving never saturates
an e-graph. `candidate_search='legacy'` remains the default.

## Comparison protocol

`tests/validate_mlp_egraph.py` performs one mechanical experiment:

1. Compare old seeded selection and e-graph extraction at the same3-candidate
   budget, and old6 versus all8 candidates separately.
2. Record1000 alternating process-local search timings after20 warmups. These
   exclude compilation, NPU lease wait and hardware measurement.
3. Reuse exactly matching retained artifacts/evidence read-only; compile and
   measure only missing candidates using the existing bounded process pipeline.
4. Admit only independent numerical checks plus official NPU trace evidence.
5. Choose each search's winner with the same existing measured policy, then
   compare old/new full-search winners in a fresh two-block model with30 paired
   repeat blocks. If both choose the same artifact, timing variation is **not**
   an e-graph gain. Record the partitioned path as a separate slow control.
6. Require a different winning implementation, ≥5% stable fresh latency reduction
   and no unresolved failures before recommending adoption for the tested contract.
   Candidate enumeration or a prediction alone cannot activate a serving path.

```
python -m unittest tests.test_mlp_egraph tests.test_semantic_tuning \
  tests.test_selection tests.test_selected_runtime
# Installed SDK Python, canonical NPU lease, owned CPU work drained first:
python tests/validate_mlp_egraph.py --output NEW_REPORT \
  --retained MATCHING_MEASUREMENT_DIRECTORY
```

For a deliberate follow-up only:
```
run_queries([query], output, {
    'mode': 'improvement', 'candidate_search': 'mlp_egraph',
    'candidates_per_query': 8, 'device_batch_jobs': 1,
})
```
The opt-in experiment does not alter existing collection/service defaults. It
rejects unsupported families/contracts rather than quietly changing their graph.
No model download, paid LLM invocation or runtime retraining is involved.

[Actual comparison and adoption decision](validation/mlp-egraph-20261108/RESULTS.md).
