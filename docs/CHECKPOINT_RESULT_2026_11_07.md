# 2026-11-07 collection checkpoint, common repairs and training comparison

**Collection stopped by request. Predictor quality improved on held-out measurements;
representative regressions passed, but the full rejected cohort and remaining models
have not all been rerun.** No SDK upgrade, reverse engineering or CPU model fallback.

## Exact stop point

| Item | Count / location |
|---|---|
| Source repositories admitted | 65, each at its pinned revision; ≤20B parameter gate |
| Fully processed candidate sets | 38 |
| Partially processed models | 4 |
| Not yet processed | 23 |
| Models with some measurements | 42 |
| Raw measurement files | 1,907 |
| Exact duplicate observations excluded | 100 |
| Evidence/timing rejects excluded | 3 |
| Unique verified observations | 1,804 in one frozen environment scope |
| Raw retained failures | 1,055 |
| Original campaign | `/root/.cache/tplmachine-collections/expanded-20261107-v2` |
| Checkpoint/index/failure packets | `/root/TPLMachine/data/checkpoints/audit-20261107-v1` |
| Source snapshot for original resume | `/root/TPLMachine/source_snapshots/collection-stop-20261107-v1` |

“Fully processed” includes rejected candidates; it does **not** mean whole-model NPU
support. These are real pretrained activation/weight-derived stateless fragments,
not whole-model inference validation. Original collection and the successor 26-model
handoff have separate STOP markers. The successor has not been started by this audit.

The [resume manifest](checkpoints/2026-11-07/resume_manifest.json) lists **all 65** source
identities, revisions, complete/partial status and retained extraction paths. Resume
the 27 incomplete entries under the original source/environment; the queue reuses
compatible completed measurements by hashes. Do not restart all 65 from scratch.
Repairs change the environment source closure and therefore use a separate campaign.

## Duplicate failures and implemented shared repairs

Refined mechanical buckets (not 1,055 independent kernel implementation requests):

| Root-cause bucket | Old failures | Action |
|---|---:|---|
| Biased linear `aten.addmm` import | 636 | One public TCL contraction+bias kernel; preserve fused accumulation/rounding |
| NPU trace not established | 160 | Bounded fresh trace attempts outside timing; never hide a CPU route |
| Native normalization import | 139 | Public FP32 arithmetic decomposition; preserve strict precision |
| Numerical mismatch | 56 | Preserve FP32 input/decomposition by disabling implicit downcasting |
| Other compile/CPU oracle failures | 36 | Preserve exact errors for subsequent bounded diagnosis |
| Wrong captured normalization axes | 14 | Verify channel semantics; canonical trailing 2D reduction |
| Invalid separate-bias CPU semantics | 5 | Remove BF16/FP16 proposals that round before adding bias |
| Compiler cache deserialization | 5 | Isolated cache for repair verification; ABI/corruption cause remains a hypothesis |
| Tactic lowering | 4 | Retain original error; no blanket support claim |

One repair implementation is shared by all matching contracts; each root cause keeps
shape/dtype/layout/precision-specific representative cases. Counts above are the
original immutable inventory, not a claim that every old failure is repaired.

Actual SDK evidence: biased BF16 `F.linear` decomposed into unsupported `aten.addmm`
before kernel lowering. The public TCL route retains contraction accumulation through
bias, then commits BF16. Direct BF16 `mm + bias` is not equivalent: a cancellation
counterexample gives fused `0.0625` versus separate `0.0`; the tolerance was not relaxed.

Some ConvNeXt LayerNorm subclasses normalize channels of NCHW input, while capture had
labelled them trailing-axis LayerNorm. Capture now verifies overridden forward behavior
against observed output before recording axes. Existing malformed fixtures are only
migrated into **new** contracts when the retained output proves the interpretation.

The first bounded regression passed 6/8; its two FP32 matmul failures passed after
implicit downcasting was disabled. The final eight-case isolated regression passed
**8/8**, with **16 official NPU Task events, zero CPU model routes and zero unknown
graphs**. It includes biased linear, native normalization, FP32 batched matmul and a
previously missing-trace attention case. The [selection](checkpoints/2026-11-07/repair_selection.json)
and [result](checkpoints/2026-11-07/repair_result.json) preserve the exact scope.

Raw artifacts and traces: `/root/.cache/TCLMachine/checkpoint-repair-v2/results`.
The eight graph timings are approximately 65–90 microseconds in this experiment,
resident-input to completed-output, with compile/load/copies/profile excluded.
These are not full pretrained-model latencies. A small synthetic TCL positive control
also passed CPU comparison and actual RNGD trace, separately from training data.

Two additional real ConvNeXt channel-normalization regressions passed **2/2**, with
4 NPU Task events, zero CPU model routes and zero unknown graphs. The first attempt
exposed an SDK `conflict between concrete labels: Concrete(0) and Concrete(3)` for
FP32 `[1,384,8,8]`. Moving channel normalization to a trailing-axis 2D view fixed the
layout conflict; packing stays inside the NPU graph. BF16 `[1,40,56,56]` also passed.
[Channel-axis selection](checkpoints/2026-11-07/channel_axis_selection.json) and
[result](checkpoints/2026-11-07/channel_axis_result.json) retain the verification.
The original eight and these two use separate source scopes; do not combine their
labels for training merely because both passed. This totals **10 representative
graphs / 20 official Task events**, not all 1,055 former failures being resolved.

Final supported Python 3.11 / installed SDK suite: **180 tests, 2 optional skips,
no failures**, after all NPU measurements completed. A first local run used unsupported
Python 3.9 without FXBEX; a first remote attempt lacked example fixtures. Both setup
problems were resolved by running the complete source snapshot on the SDK interpreter.
See [finalization.json](checkpoints/2026-11-07/finalization.json).

## Training and independent comparison

The training data comes from the original frozen collection; repair-scope observations
are **not mixed into it**. Original raw files, proofs and source remain unchanged.

- 1,417 train observations; 151 selection observations; 103 comparison observations.
- Comparison covers 3 unseen architecture groups / 49 exact-input-bound query groups.
- Canonical query and architecture overlaps with both old and new training are excluded.
- Selection/comparison groups were fixed before fitting. Original final-test labels
  were not opened. A tiny synthetic training + fresh-process reload preceded the fit.
- M0/M1 analytical baselines, M2 boosted latency and M3 ranking were evaluated through
  the existing learner. Validation selected **M2**; real fitting took **2.74 seconds**
  on 8 reserved CPU threads. The result was reloaded in a fresh process.

| Held-out metric | Previous predictor | New validation-selected predictor |
|---|---:|---:|
| Mean candidate-selection regret | 12.28% | 5.24% |
| Median candidate-selection regret | 2.61% | 0.85% |
| P90 candidate-selection regret | 42.64% | 9.31% |
| Mean absolute relative latency error | 94.65% | 12.37% |
| Prediction tie rate | 61.62% | 14.14% |

Selection regret fell by **57.3% relative** on this holdout. It is distance from the
best **measured** candidate, not the globally optimal schedule, and does not establish
a 57.3% whole-model speedup. Three held-out architecture groups are a small sample;
no significance claim or automatic production promotion is made. Tied predictions use
expected regret rather than arbitrary candidate-ID ordering. The same-data M0
baseline and full metrics are in [training_comparison.json](checkpoints/2026-11-07/training_comparison.json).
Architecture groups here are the recorded configuration signatures; generalization
to entirely unseen broader backbone families has not been established.

Trained predictors remain durable at `/root/TPLMachine/trained_models/audit-20261107-v1`;
they are outside the bulk cache and excluded from Git. Raw observations, checkpoints,
HF weights, compiler artifacts and profiler traces are also excluded from Git.

## Next work, without duplicate collection

1. Keep the original and successor jobs stopped until explicitly resumed.
2. Under the new source scope, expand successful common repairs across retained failure
   subgroups. Persistent trace absence, tactic errors, cache ABI and unsupported cases
   remain distinct; never waive trace or numerical gates to increase the pass count.
3. Resume only 27 incomplete original entries under their exact preserved source, or
   explicitly fork a new source-version campaign. Reuse pinned fixtures instead of
   downloading and extracting the same completed models again.
4. Collect enough same-scope repaired observations before fitting another predictor.
   Preserve this frozen comparison; do not tune repeatedly against its labels.

Procedure: [checkpoint training runbook](CHECKPOINT_TRAINING_RUNBOOK.md).
