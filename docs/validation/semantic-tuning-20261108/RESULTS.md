# Passed: semantic region policy and frozen NPU execution; generic ATen dispatch remains bounded

2026-11-08 (client Asia/Seoul). Additive policy, no SDK/runtime upgrade and no
replacement of validated ATen rules, measured selector or prepared runtime.

## Implemented and checked

- Semantic ATen aliases retain shape/stride, bias rounding, FP32 accumulation and
  BF16 output conditions. No unrestricted graph equivalence is asserted.
- Existing immutable registry holds multiple implementations. Snapshots mechanically
  request only affected regions; environment changes require re-evaluation.
  Unchanged snapshots produce zero requests and never mutate serving plans.
- CPU candidate pipeline optionally takes environment-bound cost hints; baseline
  and bounded unknown/uncertain exploration survive. Mixed units/sources fail.
  Existing unbiased collection and exact failure reproduction remain available.
- Search/compile/measurement explicitly rejects serving mode before filesystem or
  SDK work. Existing sealed runtime remains the serving path.
- 40 relevant tests passed locally and in installed SDK Python 3.11 on the server,
  including existing ATen, measured-selection and frozen-runtime regression tests.

## Actual RNGD experiment

Remote report: `/root/TPLMachine/reports/semantic-tuning-20261108`.
BF16 complete two-block gated MLP, each input `[1,128]`, intermediate 256,
stateless, fusion=8, MeshKind.Single, CPU fallback disabled. Static weights are
196608 logical bytes per block; this is not a physical HBM reading.

Three previously compiled, admitted implementations were reused read-only. New
registry registration generated one affected-region request; an unchanged snapshot
produced none. The shortlist retained baseline + packed gate (2 of 3), and the
existing measured selector sealed the packed implementation. Partitioned execution
was retained as an independent slow control, not included in the two-candidate
shortlist. No official cost value was fabricated for this whole MLP: the NPU run
exercised unknown-cost exploration, while estimate ranking/provider adaptation
were separately unit tested.

| Complete two-block path | Fresh resident-input/completed-output mean | Numerical | Official trace |
|---|---:|---|---|
| Unchanged baseline | 0.167334 ms | pass | 2 stage invocations |
| Selected packed gate | 0.157342 ms | pass | 2 stage invocations |
| Partitioned control | 0.279234 ms | pass | 6 stage invocations |

All 10 isolated stage invocations had NPU evidence (20 SDK task records total),
0 CPU routes, 0 unknown graphs. Two dynamic inputs and a traced output check per
path passed atol=rtol=.02; selected path max absolute error was zero for these
inputs. The baseline's largest observed error was .00146484375.

Thirty paired blocks per path, repeated resident executions, no profiler/H2D/CPU
oracle in timed windows. Observed packed latency reduction **5.971%** (1.0635x).
Drift/error heuristics passed; this is not statistical significance, global
optimality, pure device-kernel time or a full Qwen throughput claim. The unchanged
baseline remains available; automatic deployment was false.

Actual acceptance work took 4.276s. Detached job wall time was 561.702s, including
waiting for the existing wave21 collection to finish. The continuous manager was
paused by its recorded process identity, its child campaign drained, then the
canonical NPU lease was used. A guardian/finally resumed the manager on exit.
Background collection subsequently resumed; no user model or unrelated job killed.

Raw traces remain remote. Small retained receipts: [SUMMARY.json](SUMMARY.json),
[semantic_policy.json](semantic_policy.json), [isolation.json](isolation.json).
Reproduction: see [SEMANTIC_TUNING.md](../../SEMANTIC_TUNING.md). The test runner's
`--prepared-run` requires exactly matching source/environment/artifact admission.

## Remaining boundaries

- Direct `aten_runtime` is still a finite guarded dispatcher, not arbitrary ATen
  support. Registry entries do not automatically install executable user code.
- Full e-graphs, relaxed floating-point reassociation and a replacement physical
  tile/schedule optimizer are deliberately excluded.
- Retune requests are consumed by an offline coordinator. Advancing a snapshot
  before its comparisons pass would lose work; no serving auto-promotion is added.
- No new full-model Qwen/SDXL benchmark, HF release or FXBEX core change was needed
  for this additive candidate-policy change. Whole-model release gates still apply.
