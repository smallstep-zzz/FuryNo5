# Passed correctness; no additional e-graph gain — legacy remains the default

2026-11-08 (client Asia/Seoul). e-graph means **equivalence graph**.
The bounded experiment works, but does not improve this existing small MLP search.
No automatic serving change, SDK upgrade, model download, or paid LLM call.

## Comparison

One stateless BF16 gated MLP: input `[1,128]`, intermediate256, independent rounded
float64 CPU oracle; complete two-block composition for fresh performance checks.
RNGD fusion8, Single mesh, CPU fallback disabled. It is not full Qwen inference.

| Item | Existing search | Bounded e-graph |
|---|---:|---:|
| Full candidate space | 6 | 8 |
| Equal-budget comparison | 3 | 3 |
| Mean search time (1000 alternating runs) | 0.079515 ms | 0.312350 ms |
| Median / P95 search time | 0.079172 / 0.083433 ms | 0.311379 / 0.320909 ms |
| Selected implementation, equal and full budgets | packed gate, unchanged output | same artifact |
| Selected whole-region retained mean | 0.072595 ms | same measurement |
| Fresh two-block mean (30 paired blocks) | 0.160787 ms | 0.161033 ms |

The fresh ±0.15% difference is variation between **identical artifacts**, not an
optimization or an e-graph regression. No additional NPU benefit was demonstrated.
Search was approximately3.93x slower, though its absolute overhead is small.
`adopt_for_tested_contract=false`; `default_search_changed=false`.

## Accuracy and execution evidence

- E-graph saturated with13 e-nodes /9 e-classes, four guarded rules. Hash consing,
  union and congruence rebuild are implemented and tested, not just a renamed list.
- All8 extracted candidates passed CPU preflight and NPU numerical/trace admission;
  0 CPU routes and0 unknown graphs. Three matched retained candidates were reused,
  five missing candidates were compiled/measured with the actual Furiosa compiler.
- Preparation/measurement took35.286s; fresh composition acceptance4.189s.
  Detached job total236.186s includes draining existing owned background work.
- Fresh composition tests cover two dynamic inputs and isolated per-stage traces.
  All three paths (old winner, same selected winner, slow partitioned control)
  passed; their observed dynamic-input max error was0.0 for these fixtures.
  Ten stage invocations produced20 NPU task records, with no CPU/unknown graph.
- Performance excludes profiling, CPU oracle, H2D and lease wait. Previous matching
  candidate timings were reused for ranking; fresh paired comparison is separate.
  Drift/error checks are heuristics, not statistical significance guarantees.
- CPU collection/training was paused by recorded process identity; its active wave
  drained before timing. Guardian/finally resumed the manager. Subsequent one-shot
  process state was `S` (interruptible sleep, not SIGSTOP `T`).
- 47 relevant unit/regression tests passed locally and on installed SDK Python3.11.

Whole-region candidate observations (3 retained,5 fresh; not a contemporaneous
head-to-head performance claim for every row):

| Packed gate | Output parts | Explicit partition | Mean µs |
|---|---:|---|---:|
| no | 1 | no | 76.426 |
| yes | 1 | no | **72.595** |
| no | 1 | yes | 147.430 |
| yes | 1 | yes | 143.654 |
| no | 2 | split-output DAG | 195.934 |
| yes | 2 | split-output DAG | 209.234 |
| no | 4 | split-output DAG | 303.782 |
| yes | 4 | split-output DAG | 296.076 |

## Applied decision

Keep the existing fast finite search and frozen serving. Retain the bounded
experimental module, one-shot comparison runner and regression tests **opt-in**
for future new rewrite families. Do not enable it for routine collection or
serving merely because it exists. A different shape or richer rule set requires
its own budget-matched accuracy/performance test before adoption.

No reassociation, new activation, approximate kernel or reduction-axis split was
allowed. Fixed row-wise semantics and BF16 rounding boundaries remain explicit;
compiled programs are independently verified rather than presumed bit-identical.
Full-model e-graph exploration and arbitrary FX rewriting remain unimplemented.

## Reproduce

Use installed SDK Python, not a CPU-only environment. No polling is required:
start the CLI below under the existing detached `research.jobs start` supervisor,
then use its completion event/receipt. The optional background arguments safely
pause/drain owned collection and resume even when validation raises.

```
python -m optimization_playground.compare_npu --output NEW_REPORT \
  --retained /root/TPLMachine/reports/selected-runtime-20261108-v2/measurements \
  --background-job /root/TPLMachine/reports/continuous-improvement-20261108/job-v3 \
  --background-state /root/TPLMachine/reports/continuous-improvement-20261108/state.json
```

Remote evidence: `/root/TPLMachine/reports/mlp-egraph-20261108`.
Small retained files: [SUMMARY.json](SUMMARY.json), [CANDIDATE_RESULTS.json](CANDIDATE_RESULTS.json),
[FRESH.json](FRESH.json), [choices.json](choices.json), [isolation.json](isolation.json).
Raw traces/compiled artifacts stay remote. See [design and limits](../../BOUNDED_EGRAPH.md).

Relocation note: the code now lives in `optimization_playground/`, outside the
TCLMachine package. The core e-graph hook was removed; the historical measurements
and adoption decision above are unchanged.
