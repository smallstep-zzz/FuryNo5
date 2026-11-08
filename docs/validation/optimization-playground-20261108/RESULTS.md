# Separate Playground passed: seven strategies, bounded training, no TCLMachine deployment

2026-11-08 (client Asia/Seoul). Experiments now live in
[`optimization_playground/`](../../../optimization_playground/README.md), outside
TCLMachine's installed package/runtime. The core e-graph import/hook was removed. Old non-legacy search flags fail
with guidance rather than silently running a different optimizer.
The selected policy for this small finite candidate space needs **no learned
model**: guarded extraction of the baseline and packed single-program choices.
Full-model inference acceleration has not been claimed.

## Actual data and validation

- Real RNGD collection attempted13 small BF16 gated-MLP graph conditions. Eight
  had complete8-candidate pools, yielding64 admitted observations. Five conditions
  had incomplete pools; this does not mean every implementation of those graphs
  is unsupported. Their repros/individual successes remain retained.
- In total78 observations passed numerical/trace/timing admission. Four partial
  graph groups contributed14 rows excluded from equal-pool ranking; one graph had
  no admitted rows. No failed, unstable, predicted or compiler-estimated value was
  relabelled as hardware ground truth. Original data was not discarded.
- Train/validation/test split:4/2/2 complete graph groups. All candidates/fixtures
  of a graph stay together. Input to validation/test strategies excludes targets
  and source paths; normalization uses training rows only.
- All64 training-cohort observations have accepted official NPU evidence,
  independent numerical/completion checks and zero CPU-route/unknown-graph gates.
  Collector qualification started with a separate tiny1×16×32 real NPU smoke test.
- Compilation uses bounded independent CPU processes; performance windows drain
  the compile pool and lease only one candidate on NPU. Existing background work
  is safely paused/drained, then resumed by guardian/finally.
- 60 relevant unit/regression tests passed locally and on SDK Python3.11. Package
  discovery includes only `tplmachine`, `tclmachine`, `tplmachine.research`;
  Playground is not in the wheel and core source imports none of it.

## Seven methods on the same held-out graph groups

These numbers are **offline replay on real NPU labels**. Timings below measure
warm Python candidate selection on already converted data, excluding dataset
conversion, model loading, compilation and NPU execution. They are not device
kernel or whole-model inference speedups. All fixed-budget comparisons use3
candidates; the oracle is the best admitted observation in the finite8-candidate
pool, not a globally optimal compiler schedule.

| Strategy | Test oracle hit rate | Mean regret | Selection time, µs |
|---|---:|---:|---:|
| Existing seeded finite rules | 100% | 0 | 129.517 |
| Bounded e-graph regeneration | 100% | 0 | 479.905 |
| Linear ridge ranker | 100% | 0 | 9.328 |
| Timing-profile / nearest-shape transfer | 100% | 0 | 7.690 |
| Nonlinear RBF ranker | 100% | 0 | 45.068 |
| Learned + structural/transfer portfolio | 100% | 0 | 129.947 |
| Extraction from the converted pool | 100% | 0 | 83.514 |

This pilot does not establish that one learned model is generally best: there are
only2 test graphs, and all methods at budget3 found the same observed optimum.
Small timing differences are not statistical significance claims.

## Improvements beyond the first unsuccessful e-graph result

1. Compare complementary methods instead of dropping the e-graph idea. The
   extraction method reuses converted candidates instead of re-saturating an
   already known graph. Tests prove identical candidate order in the supported
   finite space. Hybrid variants reuse fitted parents rather than train/call an
   LLM or generate TCL repeatedly.
2. Validate both parameters and candidate budget. Eleven parent-model fits form14
   trainable/composed configurations;42 configuration/budget comparisons cover
   budgets1–3. Control-method budget comparisons are additional, without model
   fitting. Training + validation took0.597s; the complete CPU replay workflow
   took1.391s on the server. NPU data was reused across all these comparisons.
3. Remove avoidable decision work. Baseline metadata is precomputed, and the
   extraction top2 fast path is guarded by the known candidate-ID set. It returns
   exactly the generic structural order, not an approximation of the MLP.
   Hybrid skips secondary expansion when its first choices already fill budget.

Validation selected **extraction at budget2**. On the2 unseen test graphs it
retained100% oracle hits and0 regret, with0.865µs warm selection overhead. The
candidate-trial count is **33.3% lower than budget3** in replay. This is not proof
of33% less cold compile wall time or33% faster model inference: shared caches,
compiler costs, and new graph distributions require separate live verification.
The simple policy is a Playground proposal only; no TCLMachine default or serving
registry was changed. Learned/transfer/nonlinear strategies remain available.

The method and budget were chosen on validation. Final test results are reported,
not used to change fitted weights or choose hyperparameters. Later static code
optimizations preserve candidate order; they do not inspect target values.
Validation misses, not final-test misses, populate automatic improvement packets.

## Error diagnosis and recovery

The initial collection deliberately refused to train when its candidate pools
were incomplete. The mechanical doctor groups error signatures and emits at most2
bounded examples per group. Across retained attempts it reported:

| Signature | Unique graph/candidate/signature occurrences |
|---|---:|
| Compiler reports no populated tactic | 19 |
| Cached-output deserialization failure | 12 |
| Unstable measurement | 1 |

These are reported signatures, **not proven common root causes**. The remaining
incomplete pools are not described as fixed. SDK/private binaries were not
analysed or patched, and shared caches were not deleted.

Two orchestration bugs were fixed: a candidate-local unstable record incorrectly
halted resumption, and pausing a producer during its between-wave transition
prematurely failed the handoff. Regression tests now distinguish candidate-local
rejection from integrity/environment corruption. Verified compiled artifacts can
be remeasured once; rejected attempts are archived. Handoff waits for state-file
events, safely drains an active wave or acknowledges idle state, and always resumes
the owned producer. Integrity/environment mismatches still halt immediately.

Compiler caches are isolated by SDK/environment. Retrying uses an explicit flag,
not an endless loop. The collector expands a deterministic small-shape worklist
only until8 complete graph groups are available, up to16 attempted conditions.
Unsupported/incomplete pools remain in diagnostics instead of poisoning training.

The successful collection/recovery job took733.668s including waiting for owned
background work. Earlier failed attempt receipts are retained; queued jobs overlap
and their waiting durations must not be summed as hardware execution time. The
CPU-only v5/v6/v7 replays did not recollect or recompile NPU data.

## Durable paths and reuse

- Canonical source: `/root/TPLMachine/optimization_playground` → immutable source
  snapshot under `/root/TPLMachine/playground_versions/v7`.
- Raw observations/fixtures: `/root/.cache/TCLMachine/optimization-playground/pilot-20261108/measurements`.
- Converted dataset: same cache parent, `dataset-v7.jsonl`.
- Trained models and metadata: `/root/TPLMachine/playground_models/pilot-20261108-v7` (**outside cache**, excluded from git).
- Reports: `/root/TPLMachine/reports/optimization-playground-pilot-20261108-v7`.

Source/recipes remain in git; raw datasets, EDFs, weights and fitted parameters do
not. Recreate or replay using the [Playground commands](../../../optimization_playground/README.md).
`queue_replay` chains on completion events and records phase receipts; no repeated
LLM polling is required. Existing continuous improvement work resumed (recorded
producer state `S`, not stopped `T`).

Small audit files: [comparison](COMPARISON.json), [data summary](DATA_SUMMARY.json),
[training summary](TRAINING_SUMMARY.json), [collection summary](COLLECTION_SUMMARY.json),
[diagnostic groups](DIAGNOSTICS.json), [process attempts](PROCESS_ATTEMPTS.json).
