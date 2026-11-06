# Research implementation (0.3.0)

Implemented: logical GEMM/reduction mapping analysis, staged latency/resource
simulation, effective cost-profile fitting, prediction-guided experiment selection,
resumable implementation contracts, and an optional standalone RNGD→FXBEX path.
Real NPU evidence and current numerical results are in RESEARCH_VALIDATION.json.
This is not a cycle-accurate TCL/vISA emulator or a general model compiler.

## What changed, and why

| Previous gap, checked against 3ddd1ab | Decision / actual implementation |
|---|---|
| simulate.prepare reserves every resource for one duration | KEEP legacy IR v1; ADD stages.lower / simulate_pipeline / simulate_phases. Result latency, issue interval, in-flight queue, dependency completion and explicit DMA/compute phases differ. Shared bandwidth uses declared resource shares. |
| search varies offsets and source/critical order | KEEP generic validated search; ADD semantics.gemm/reduction to derive tile loads, persistent reuse, partial sums, tail padding, intermediate capacity, actions and calls. legal_mapping rejects representations unsupported by the adapter. No bank mapping invented. |
| residual Ridge does not change simulator costs | KEEP residual baseline; ADD costmodel.fit_cost and simulate_cost. Fit nonnegative effective call/compute/transfer coefficients, store old/new parameters, version/profile and stable disjoint workload validation. Retain previous/call baseline when proposal is worse. |
| compiler collection is not semantic reconstruction | ADD contracts.graph_links and public export.normalize_metadata_assertions. Preserve module/stack, transformed graph operator and artifact identity. Trace attribution remains isolated graph scope; raw task names do not establish individual vISA timings. |
| paired Linear candidates all measured before ranking | MOVE paired controllers to tplmachine.scheduled / legacy_campaign; retain FHA wrappers. ADD adaptive.run with explicit exploration, exploitation, baseline/repeated checks, bounded compiler/device/wall/memory/zero-LLM budgets and durable claims. |
| raw measurement without analytical prediction excluded by train_ready | KEEP raw labels independent of residual features. New internal cost fitting consumes completed compatible raw labels directly. Absence of residual training data does not disable lookup, bounded comparison or internal cost fitting. Legacy train_ready still requires explicit predictions and ≥30 independent groups. |
| padded full-output D2H compared to single-row model objective | Distinct measurement contracts. FHA refuses a scheduled full-row report as model-performance selection. New standalone workload's returned full output is its actual objective. Accuracy trace and unprofiled timing are separate. |
| universal rows16 and phase assumptions | Legacy compatibility default only. select_configuration accepts baseline_config; new core uses candidate IDs and workload contracts. Phase contract also accepts inference, transfer and load. |
| feature success treated as model delivery | delivery.build_bundle binds all source artifacts, weights, runtime/IO/state metadata and manifest semantics. FXBEX packages it. Two fresh worker reload gates separate provisional and final delivery. |

## Actual call flow and ownership

```
ModelSpec / WorkloadSpec / Target
  contracts + optional Registry lookup
  -> torch_backend.candidates (registered GEMM/reduction translators)
  -> semantics features + legality
  -> adaptive.choose
  -> ProcessRunner (official export + compiler, isolated NPU worker)
  -> trace + CPU oracle + unprofiled completed samples
  -> ExperimentStore raw records
  -> costmodel.fit_cost -> versioned profile -> simulate_cost
  -> next adaptive.choose
  -> workflow.deliver -> provisional FXBEX -> independent reload
  -> delivery.build_bundle -> FXBEX package.build -> final fresh reload
```

Supported family translations import no FHA modules. FXBEX and the official SDK
are optional execution/packaging dependencies, not duplicated implementations.
FHA owns minimal repro, new kernels and compiler adapters. Existing queue, lock,
80-core budget, memory backpressure and NPU exclusivity are retained. Its old
campaign entrypoints now delegate orchestration to TPLMachine. The standalone
runner isolates each SDK context in a child process; the coordinator never retains
NPU allocations when a reload worker starts. The legacy scheduled route keeps
CPU preparation and NPU consumption pipelined. The new adaptive route waits for
real measurements before choosing dependent work; it does not speculate future
measurements or claim concurrent PE partitioning.

`support-plan` emits a full SupportGap from a model node's explicit support_request
and an immutable resume ID. `register` accepts a tested ImplementationBundle.
The same graph can resume after registration; model names are not lookup keys.
A missing registry entry is not proof of an unsupported hardware operation.
Automatic new TCL synthesis is still FHA's job and is not implemented here.

## Motif/source → code → test → hardware

The pinned source file/function/commit/license audit is
[UPSTREAM_SOURCE_AUDIT.json](UPSTREAM_SOURCE_AUDIT.json). `scripts/audit_upstreams.py`
rechecks pinned source hashes mechanically without installing those frameworks.
All implementations below are independent, principle-level implementations; no
upstream source or x86/GPU microarchitecture constants were copied. A license
reported unknown/NOASSERTION blocks direct code/data reuse, not independent ideas.

| Source and relevant principle | Adopted subset / code | Automated tests | Hardware boundary / next selection |
|---|---|---|---|
| LLVM-MCA Scheduler::issueInstruction / updateIssuedSet; uops.info operand latency vs reciprocal throughput | stages: latency vs issue occupation, queue and dependency readiness. uops numbers are not RNGD constants. | synthetic 10 tasks, latency10/II2 ->28; dependent ->100; bounded queue, DMA/shared-bandwidth tests; optional Rust parity uses the same lowering. | Hardware graph timings do not identify issue interval. No RNGD pipelining profile is claimed. |
| Timeloop BufferLevel evaluation; MAESTRO cost/reuse analysis; ZigZag CostModelEvaluation; LLMCompass Matmul | semantics: tile/index extents, explicit persistent tensor reuse, tail and partial-sum traffic, double-buffer capacity; action counts separate from optional prices. | hand-counted GEMM, equal-FLOP/different-traffic mapping, partial spills, unknown prices, adapter legality. | Public core-ATen column-chunk graphs are the expressible mapping subset; compiler may fuse them. No private compiler tiling control claimed. |
| Accelergy actionDynamicEnergy/Estimator: action counts vs prices | semantics.action_estimate + costmodel separate features and costs. | unknown prices remain unknown; known toy prices sum exactly. | Physical energy and physical DMA traffic remain unknown. |
| DiffTune ParamLstm surrogate idea; uops.info controlled measurement; Accel-Sim tuner.py | effective nonnegative parameter fit, stable workload splits, raw observations, explainable changes and rollback; original residual Ridge remains. No differentiable simulator is claimed. | synthetic heldout cost recovery, upper-bound rejection, profile used by event simulator. | Actual compatible unprofiled graph labels update costs and the next selection. Do not infer individual hardware parameters when terms correlate. |
| TVM SearchStrategy/MeasureCandidate and MetaSchedule loop | separate candidates, legality, features, model, strategy, process runner, store, calibration and acceptance functions. | measured feedback changes choice; duplicate claims, failure scopes, evidence invalidation, baseline preservation. | Hardware partial-space campaign; independent shape evaluation. Rank ties explicitly reported; tiny-workload host overhead can dominate. |
| FlowSim merge_traces semantic tracing | contracts.graph_links and artifact/trace receipts, metadata assertions checked before removal. | static assertions preserved on mismatch, same-shape/different-stride contracts, resume/registry test. | Isolated graph/task evidence only; many-to-one mapping retained, never instruction attribution from overlap. |
| Furiosa opt / opt-models / schedule-viewer | KEEP torch SDK route; optional native capture stays separate and version checked. | existing schedule sideband/native adapter tests. | SDK2026.4 compile_from_visa requires opt>=0.5,<0.6, installed0.10 rejected; host cc linker missing. Actual native schedule fixture unavailable, no fabricated native baseline. |
| Furiosa perf / metrics-exporter | Service-level benchmark vs cycle-counter/SMI telemetry kept separate from graph completion evidence. FXBEX MemoryTelemetry caches request snapshots for5s and always refreshes load/unload boundaries. | telemetry rate-limit/force tests; execution receipts. | Same small package reloaded before/after telemetry fix; kernel timing and API wall time reported separately. SMI zero/HBM allocator visibility unchanged. |

## Reproduce

Use the installed SDK-compatible interpreter. Do not pip-upgrade the SDK:

```bash
# Install these source checkouts into the matching environment; optional backend.
python -m pip install -e /path/to/FXBEX -e /path/to/TPLMachine
python -m unittest discover -s tests -q
cat > /tmp/gemm.json <<'JSON'
{"family":"gemm","shapes":[[16,256,256]],"chunks":[256,128,64]}
JSON
RAYON_NUM_THREADS=80 tplmachine optimize /tmp/gemm.json \
  --output /large-disk/new-run --max-trials 2 --deliver
```

`--deliver` needs one selected workload group. Two of three candidate graphs are
measured; this is not a global optimum claim. Use a fresh output directory after
implementation drift. Exact-condition replay reuses verified receipts and hashes,
not old paths alone. `compiled-unvalidated.fxbex` is provisional, `validated.fxbex`
requires BuildBundle and fresh-process tests. No package is auto-published.
The family registry API and support-plan/register CLI permit custom workload
adapters; they do not parse arbitrary model weights to infer operations.

Performance sample completion is explicit full-output D2H. Nine warm repeats are
separate from official trace; three packaged request repeats include input upload,
output conversion and runtime bookkeeping. A 5% guard is not a confidence bound.
Profiling/clock domain/backend/cache/state/shape/stride contracts must not be mixed.
Budget admission is at job boundaries: a running compile is not killed by a short
wall timeout. Large model testing remains limited to20B total parameters; these
fixtures are far below the limit and no pretrained model was downloaded.

## Limits and next priorities

1. Independent small-shape accuracy is evidence for this backend/finite set only.
   More independent families/shapes are needed before global predictor claims.
2. Current effective fit cannot reliably separate physical bandwidth and compute
   from host-dominated graph timings. Zero fitted coefficient is not infinite
   bandwidth or zero traffic. No claim of calibrated statistical intervals.
3. Ridge residual/alternative ML comparison remains deferred until enough disjoint
   groups exist. No MLP/tree was trained on duplicated repetitions.
4. Native SDK bridge/toolchain and official schedule fixture remain blocked; no
   ABI gate bypass, SDK upgrade, REA or proprietary binary analysis performed.
5. Generic raw TCL/vISA→semantic IR, automatic new TCL generation, arbitrary model
   loaders and stateful full-model autotuning remain unimplemented. Existing
   Qwen candidate SIGSEGV is unresolved and does not authorize promotion.
6. Rust parity is testable with TPLMACHINE_NATIVE; without an installed trusted
   executable/toolchain, report the skip rather than implying verified parity.

## Observed result summary

The final partial campaign measured8 of13 expressible GEMM configurations across
six workloads, with a call/effective-cost profile influencing later selections.
Two previously unseen shapes (four candidates, kept outside fitting/selection)
had8.52% mean absolute prediction error vs10.33% for the fixed first-workload
call baseline. Both ranking pairs were ties: no useful ranking-accuracy or general
speedup claim follows, despite zero measured-set top1 regret for that tie order.
The legacy-exhaustive/random/first-choice rows in the report replay these same
measured candidate sets; they are not reruns of old Qwen binaries. Native official
schedule selection remains unavailable.

GEMM and reduction each produced a content-bound FXBEX and passed provisional and
final fresh-process reload/repeated calls with no FHA modules imported. The final
feature set contains12 verified configurations (24 NPU task events); packaged
reload gates are reported separately. CPU routes, unknown graph verdicts and
execution-time compiler calls were zero in these scoped experiments. Repeating
the reduction campaign reused both records with zero new compile/NPU time charged.

Use profiles/VERSION.json generated by adaptive.run as --profile PATH in another
compatible workload. SDK/device/backend/source drift is rejected; shape itself is
a workload feature, not a different environment. The stored profiles describe
effective completed graph cost, not physical issue rates or HBM bandwidth.

Final local regression: TPLMachine77 run /75 pass /2 optional Rust skips; FXBEX118
pass; FHA28 targeted pass. Default Python-only use still imports no SDK. The
normal optimize path writes analysis.json with stable ModelSpec, WorkloadSpec
and Target IDs, looks up implementation contracts and registers newly measured
implementations in the shared registry. Registry state does not change resume ID.

Compiler-call timings include SDK cache behavior; they are not cold-from-scratch
compile times. Official compiler caches were reused, not cleared for this study.
