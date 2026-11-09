# Optimization Playground

Separate experiments for choosing optimization strategies. This folder is **not
part of the TCLMachine wheel, runtime, serving path, or default collection policy**.
TCLMachine never imports it. Experiments may call its existing read-only helpers
and safe SDK adapters, without registering a strategy or monkey-patching its code.

## Frontier Lab: two focused experiments

`frontier_lab.py` combines two new experimental paths, without changing the
production selector or the running collection service:

1. **Budget-aware progressive racing** (`adaptive_race.py`). Check legality first,
   reuse an exactly matching compiled artifact, and compare promising candidates
   with 4 → 12 → 30 paired samples. Screening decisions require at least 12 pairs.
   Optional cost hints order work; a reserved exploration budget protects one
   different implementation mechanism from an incorrect estimate. Fresh numerical
   and NPU-trace gates remain mandatory. Uncertain candidates stay pending and
   retain the verified baseline. This aims to avoid full-budget measurements for
   every candidate; the screening interval is a heuristic, not a calibrated
   statistical guarantee.
2. **Candidate-local failure domains** (`fault_domains.py`). Reuse a serial isolated
   worker across one graph's phases to retain SDK imports and resident programs.
   A crash or deadline kills that worker, leaving the coordinator, baseline and
   other candidates intact. Exact unsupported/numerical/CPU-route failures are
   remembered within the session; transient failures have bounded retries and a
   scoped circuit breaker. Close the worker after each graph to release residency.
   Receipts are bounded JSON; immutable evidence commits reject conflicting data.

The exact key binds the complete graph/input/weight contract, implementation source
closure and SDK/device/protocol. Only legality, cost hints and compiled artifacts
are reusable; numerical gates and timings are always fresh. Missing or modified
local artifacts invalidate compile-cache entries. These are trusted local callbacks,
not a sandbox for executing untrusted model code.

`frontier_sdk.py` supplies a **deferred** adapter for the existing static region
families (`residual_gated_mlp`, `attention_qkv`, `residual_layer_norm`). Its official
baseline must compile and pass the gates; it does not silently substitute another
baseline. It requires the managed corpus service to be drained/paused, then holds
its manager lock and the canonical exclusive NPU lease throughout a graph race.
Compile/loading/profiling/admission are excluded from the paired timing windows;
windows measure synchronized complete resident calls, including host dispatch.

Future manual SDK experiment (not run as part of this change):

```bash
python -m optimization_playground.frontier_sdk \
  --family attention_qkv --shape 1 16 64 \
  --artifacts /path/to/cache/frontier \
  --paused-service /path/to/paused/service --output /tmp/frontier-spec.json
python -m optimization_playground.frontier_lab \
  --spec /tmp/frontier-spec.json --output /path/to/new/report
# A later race may add --cache /path/to/previous/report/compile-cache.json
```

Reports include per-candidate stage receipts, pending reasons, paired ratios,
charged optimization time and cache hits. Output is advisory with
`runtime_promotion=false`. Only synthetic control-flow invariants have been
checked for this addition; real SDK compatibility, speedups, hardware selection
quality and whole-model acceptance remain deferred. No new training data or
hardware performance claims are produced by those checks.

## Separate strategy files

| File | Behavior | Training |
|---|---|---|
| `methods/legacy.py` | Existing finite rules + seeded, stratified candidate budget | none |
| `methods/egraph.py` | Bounded MLP e-graph + structural extraction | none; no pretend training |
| `methods/learned.py` | Linear ridge cost ranking | train-only scaling, validation-only regularization |
| `methods/rbf.py` | Nonlinear RBF cost ranking | regularization/kernel width chosen on validation |
| `methods/nearest.py` | Exact timing-profile reuse + nearby-shape transfer advice | known training profiles; unseen shapes are predictions |
| `methods/hybrid.py` | Learned exploitation + e-graph/transfer/extraction diversity | reuses trained parents, validates portfolio choice |
| `methods/extraction.py` | Extract from preconverted candidates, with an equivalent guarded top2 fast path | none |

The common interface is `fit(training_rows) -> model` and
`rank(unlabelled_candidate_rows, model, budget) -> candidate IDs`. Only training
rows contain labels. Validation/test rank calls receive contract/features/IDs,
**never execution-time targets or source paths**. The coordinator checks returned
IDs and computes scores from separately retained ground truth.

Add a strategy as a new module, then explicitly add it to `experiment.METHODS`.
For a trainable strategy also add its finite parameter grid in `train`; declare
parent-model wiring there for a composed strategy. This is a trusted code registry,
not automatic loading of arbitrary modules from model data.
Do not edit the TCLMachine compiler/runtime to try a strategy. New model families
need an explicit data/feature adapter and numerical checks; this pilot covers
stateless BF16 gated MLPs only.

## Data conversion, training and comparison

Run from the source checkout root with Python3.10+. Training uses NumPy (`pip
install numpy` if absent in this separate experiment environment). Existing RNGD
SDK installation is needed only for NPU collection; it is never upgraded here.

```bash
python -m optimization_playground prepare \
  --input /path/to/measurement_run \
  --output /path/to/playground-data/dataset.jsonl

python -m optimization_playground train \
  --data /path/to/playground-data/dataset.jsonl \
  --output /path/to/playground-models/run1

python -m optimization_playground compare \
  --data /path/to/playground-data/dataset.jsonl \
  --models /path/to/playground-models/run1 \
  --output /path/to/playground-reports/run1.json
```

`prepare` accepts repeated `--input`. It reads small `prepare.json` /
`measurement.json` records, verifies existing official numerical/trace/completion
and proof-hash gates, derives features from contracts/plans, and removes duplicate
contract+plan observations. It rejects mixed environments unless one environment
hash is selected explicitly. It does not copy weights, EDFs or raw traces.
Compiler estimates and predictions are not silently used as hardware labels.

Graph contract groups are deterministic and disjoint across training, validation
and test. All candidates/fixtures of the same graph stay together. At least6
independent groups are required; the accepted pilot cohort has8 (4 train /2 validation /
2 test); unsupported/incomplete graph groups remain in diagnostics, not training. Feature statistics use training groups only. Fourteen bounded configurations (3 ridge, 6 RBF, 2 neighbour counts, 3 portfolio
variants) are compared only on validation. Parent fits are reused by hybrids. Validation also compares candidate budgets1–3
(42 trainable configuration/budget comparisons); held-out test scores do not retrain the model.
Dataset hashes prevent a different dataset being substituted after training.

The selected method is chosen on validation, not by looking for the best test
result. The report includes per-method oracle regret/hit rate at equal candidate budgets,
search time and per-graph details. These are **offline replay** scores from NPU
observations, not fresh whole-model speedups. A replay winner is a proposal for
later paired NPU/model verification, never an automatic runtime replacement.
Training here means fitting the optimization ranker, not changing model weights.

## Optional actual NPU pilot

`collect.py` is the isolated hardware adapter. It reuses unchanged TCLMachine
compile/watchdog/evidence primitives. Compiler caches are isolated by SDK/environment; shared global caches are not
deleted. CPU preparation uses independent bounded
processes; all compile futures drain before performance windows. One canonical
NPU lease admits **one candidate at a time**. Existing matched evidence may be
reused read-only. Failures remain JSON receipts; unknown or failed observations
cannot enter the prepared dataset.

The pilot first qualifies a tiny1×16×32 kernel, then collects up to16 MLP shapes
until8 complete graph groups (8 admitted candidates each) are available. It starts
with8 shapes and expands only when the complete-cohort target is unmet. Failed
shapes remain documented; incomplete groups are excluded from ranker training,
not relabelled as slow CPU execution. It does not download full Hugging Face models. Raw data and
fixtures go under `/root/.cache/TCLMachine/optimization-playground`; reports and
trained rankers stay outside cache and outside git. Recipes/code stay in git so
removed cache data can be regenerated.

```bash
# Use the installed, matching SDK Python. Do not run this with an unrelated
# environment. The existing background campaign must be drained for fair timing.
export PLAYGROUND_PYTHON=/root/.cache/tpl-campaign-host-env/bin/python
export PYTHONPATH=/root/TPLMachine:/root/TPLMachine/improvement-20261108:/root/TPLMachine/current
bash /root/TPLMachine/optimization_playground/run_pilot.sh \
  /root/TPLMachine/reports/playground-run1 \
  /root/.cache/TCLMachine/optimization-playground/run1 \
  /root/TPLMachine/playground_models/run1 \
  --retained /root/TPLMachine/reports/mlp-egraph-20261108/measurements \
  --background-job /root/TPLMachine/reports/continuous-improvement-20261108/job-v3 \
  --background-state /root/TPLMachine/reports/continuous-improvement-20261108/state.json
```

For SSH disconnect safety launch this script through existing
`python -m tplmachine.research.jobs start JOB bash optimization_playground/run_pilot.sh ...`.
Return after readiness; completion uses the supervisor's pidfd event/receipt,
not an LLM polling loop. `DATA_DIR/measurements/progress.json` shows the current
query; the four report JSON files identify completed phases. To stop collection,
write `{"stop":true}` to `DATA_DIR/STOP.json`; worker stop checks are bounded at5min
and candidate boundaries. Background work resumes on success or exceptions.
Use new output directories; existing datasets/models/reports are not overwritten.
If training/evaluation fails after collection, reuse the retained dataset and rerun
only `train`/`compare`; do not repeat NPU collection.

The previous e-graph hardware A/B is also moved out of core:
`python -m optimization_playground.compare_npu --help`.
See [that result](../docs/validation/mlp-egraph-20261108/RESULTS.md) and
[the new playground pilot](../docs/validation/optimization-playground-20261108/RESULTS.md).

## Mechanical triage and bounded improvements

```
python -m optimization_playground diagnose --input /path/to/measurements \
  --comparison /path/to/comparison.json --output /path/to/diagnostics.json
```

`diagnose.py` groups repeated cache-serialization, no-tactic, unstable-timing and
other failures, with at most2 short examples per group. Ranking hard cases come
from **validation**, not the final test. Inspect those groups first rather than
reading all logs or asking an LLM per candidate. If final test failures are used
to redesign an algorithm, retire that test cohort into development and collect a
new held-out cohort before claiming generalization.

`--resume` preserves accepted observations and skips known failures. An explicit
`--retry-failed` permits one orchestrated retry: unstable timing reuses the verified
compiled artifact; failed compilations use an SDK-scoped cache. Rejected attempts
are archived, integrity/environment mismatches halt, and admission thresholds are
never loosened. The background handoff uses file events, so an idle/transitioning
producer does not cause a premature device experiment or LLM polling loop.

Ideas adopted, with limits:
- [NVIDIA TensorRT timing caches](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html): reuse trusted measurements only with compatible inputs/environment. Neighbour transfer is labelled advice, not an exact cache hit.
- [TVM MetaSchedule](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html): separate candidate generation, cost ranking, builder/runner and feedback database. Here the design space is only8 typed implementations, so a large evolutionary population would add work without new candidates.
- A budgeted portfolio mixes learned ranking with structural/transfer diversity instead of discarding one method after one disappointing result.

These are borrowed design principles, not TensorRT/TVM execution on RNGD or their
published speedup claims. No vendor library, SDK or compiler is replaced.

## Repeat experiments without recollecting NPU data

```
python -m optimization_playground.queue_replay \
  --after /path/to/collection-supervisor-job \
  --input /path/to/measurements --data /path/to/new-dataset.jsonl \
  --models /path/to/new-models --report /path/to/new-report
```

`--after` is optional and uses a process-completion event. The command writes
`phase.json`, trains all strategies on the same frozen split and emits compact
summaries; detailed records stay in report files. It does not reserve the NPU or
repeat collection. Use a fresh data/model/report name for each source version.
Immutable source snapshots are useful when experiments are queued: do not edit a
running experiment's code. The current server uses source snapshots under
`/root/TPLMachine/playground_versions`, with the canonical Playground path pointing
to the chosen source version. All algorithm source stays outside disposable cache.

The top2 extraction fast path is allowed only for the known typed candidate IDs
and produces exactly the generic structural extractor's order. It avoids repeated
work after conversion; it does not approximate the MLP or change NPU kernels.
Current pilot results favour this simple untrained policy: budget2 retained the
observed optimum on2 held-out graphs, reducing replay trial count by33%. This
is not a full-model inference speedup or a universal optimization result. Learned/transfer/RBF
models remain retained for future domains; no method is declared globally optimal.

## Live Opening League (independent experiment)

```bash
python -m optimization_playground.live_opening_league \
  --retained /path/to/admitted/measurements \
  --models /path/to/playground-models --output /path/to/fresh-report \
  --background-job /path/to/owned-supervisor-job \
  --background-state /path/to/owned-state.json
```

This executable experiment binds the existing public RNGD Runnable adapter,
verified artifacts, fixture, numerical oracle, profiler, lock and event handoff.
Structural, learned, nearest-profile and anti-fusion experts nominate unique
plans. Repeated gated-MLP blocks share a tactic; successive halving eliminates
slower plans. Whole-composition ablations can override an individual block.
An unchanged baseline remains eligible. Fresh alternating timing blocks compare
the winner with the previous packed implementation. Identical plans count as
zero improvement. Tracing, CPU preparation and lock waits are outside timing.
A conservative log-ratio screen is labelled heuristic; it is not a formal
sequential statistical guarantee. The experiment never promotes production code.

Supported executable scope is **two stateless BF16 gated-MLP blocks of the same
contract and weights**, using the existing eight admitted implementations.
This completes that execution path, not a universal graph optimizer. Stateful
attention, heterogeneous whole models and new kernel generation are unsupported;
unknown families fail explicitly. It does not replace compiler tiling/scheduling.
No improvement is promised when the existing packed path already wins.

For frozen held-out replay, use `python -m
optimization_playground.compare_opening_league --data DATA --models MODELS
--output REPORT`. Replay search time and oracle-hit rates are separate from live
NPU inference speed; replay cannot establish a hardware improvement.

### Fast official estimator screen (no NPU execution)

```bash
python -m optimization_playground.official_mlp_estimates \
  --retained /path/to/admitted/measurements \
  --output /path/to/fresh-estimate-report \
  --cache ~/.cache/TCLMachine/opening-official-estimates
```

Uses public `furiosa.tcl.specialize_kernel` and the existing cached
`CostEstimator` → `furiosa-tcc --evaluate-tcl --target-npu renegade-8pe` path.
One complete gated MLP is expressed as baseline and gate/up-packed TCL, with
explicit BF16 intermediate boundaries. The current Torch artifacts cannot be
passed directly to this CLI: `Dfg.pprint()` returns Python graph text, not TCL.
Therefore these costs describe the **new TCL expressions**, not a cost extraction
from the retained Runnable. They remain numerically unvalidated until a separate
NPU gate. No partial-stage costs are summed into a request latency.

The first small SDK2026.4 run returned 11,203 vs8,096 estimated cycles in0.425s
for both evaluations:27.7% lower estimated cost, zero NPU calls. This is neither
27.7% measured latency improvement nor a new improvement over the previous packed
path. Source/tool/target-keyed estimates are reused automatically; unknown costs
stay unknown, and partial/failing CLI runs exit nonzero. Result JSON records unit,
origin, scope and promotion=false. See the [retained report](../docs/validation/opening-league-20261108/RESULTS.md).

Use official estimates to shortlist candidates cheaply, then run numerical,
trace and fresh paired timing gates only for promising comparable programs.
Missing trace alone may be retried up to3 times outside timing; numerical or CPU
model execution failures cannot be retried into acceptance. Invalid optional
compositions are reported and excluded; failure of a baseline/control stops the
experiment. Stateful workloads need a separate restoration protocol.

## Device-specific graph combinations

[Device graph portfolio](DEVICE_GRAPH.md) adds semantic region matching,
device/SDK-specific cost books, explicit layout adapter costs, pure dead-branch
removal and bounded graph-cover search. It keeps the entire compiler graph as a
baseline option and proposes combinations instead of choosing each ATen op in
isolation. Official estimate data is currently RNGD MLP only; other families and
Warboy require their own records. The production core remains unchanged.

### Actual TCL versus existing Torch artifact

[The real comparison](../docs/validation/tcl-portfolio-live-20261108/RESULTS.md)
found no reliable additional kernel gain. A raw-artifact control removed the
apparent benefit caused by different host wrappers. Keep the existing route.
`validate_tcl_portfolio` tests one explicit `--rows 1` or `--rows 16` per fresh
process, official traces and numerical gates before30×512 completed-call timing.
It does not promote a wrapper-only speedup or change production code.
