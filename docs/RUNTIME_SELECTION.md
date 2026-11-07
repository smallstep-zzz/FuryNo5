# TCL grouping, offline selection and runtime binding

## Question and conclusion

There are three independent decisions:

1. Which operations are one optimization region, and which alternative whole/
   packed/folded/partitioned programs implement its **same semantics**?
2. Which accepted implementation is fastest for the exact workload?
3. Which prepared artifact actually runs when the model calls that region?

Fast runtime lookup does not imply that global performance optimization is simple.
The expensive exploration can happen before serving. A small compatibility lookup
can then choose an already optimized implementation. A runtime must not be assumed
to compare every independently generated TCL implementation on each request.

## Furiosa runtime: facts versus working hypotheses

| Statement | Evidence / status |
|---|---|
| FXB contains ahead-of-time compiled programs, with architecture/compiler/runtime compatibility and execution buckets | Documented [official FXB lifecycle](https://developer.furiosa.ai/v2026.4.0/en/furiosa_llm/fxb.html) |
| Our Torch adapter calls the exact prepared Runnable registered by its custom operator | Local `aten_runtime` implementation; earlier small NPU tests |
| Adding an FXB manifest kernel reference does not prove the model execution plan calls it | Earlier manifest-C experiment: explicit manifest lookup only; automatic LLM routing untested |
| Native dispatch can promote to a larger tokenwise bucket when an exact entry is removed | Controlled SDK2026.4 Qwen3-8B manifest ablation and request-window NPU cycle traces; see below |
| Native runtime chooses the globally fastest arbitrary TCL implementation automatically | **Not established**; do not rely on it |
| One whole graph / one Runnable means one physically fused NPU kernel | **False inference**; compiler physical schedule remains unknown without evidence |
| Internal caches, overlap and memory management determine observed speed | Plausible factors to measure, not established explanations for a specific slowdown |

The proposed implicit model is: **offline generate/compile/rank → bind a verified
choice → runtime validate compatibility and execute**. Hardware scheduling inside
the chosen program is a separate SDK responsibility. We do not replace it.

## Existing capabilities and missing link

`research.l2_rules` already proposes whole/packed/partitioned gated MLP and
whole/folded/partitioned Conv-BN-ReLU candidates. `l2_runtime` serializes actual
program boundaries, including paths with more programs than a source rule suggests.
`backend.measure_batch` measures the **complete region**, including dispatch and
completion, while excluding compile/load/transfers/profiling. It checks the oracle,
intermediate values and per-program NPU traces.

`learning.train` selects a predictor; `validation` evaluates candidate rankings.
Those are not deployment bindings. The ordinary `aten_runtime.optimize` uses a
separate fixed mm/biased-linear path and did not consume a measured L2 winner.
Registry's first compatible entry is also not a performance selector.

## New explicit connection

`research.selection.select_measured_plan`:

- Admits retained official-trace/numerical/completion/file-proof evidence through
  the existing `evidence.admit` and checks prepared files through `l2_runtime.verify`.
- Compares the same query, original fixture/input binding, logical contract, model,
  SDK/device/protocol scope. Packed runtime inputs can differ while the logical
  workload remains identical. Incompatible candidates cannot win.
- Optimizes whole-region **weighted arithmetic mean** `duration_ns`, not a sum of
  primitive timings and not the median used by a different legacy selector.
- Requires an admitted measured baseline. Predictions alone cannot activate code.
  Default minimum gain is 5%; ties/small improvements retain the baseline. This is
  a practical guard, not statistical significance or confidence calibration.
- Seals the candidate, artifact/DAG/input/metadata/evidence hashes into a decision.
  The hash detects changes; it is not a cryptographic signature or hardware attestation.

Mechanical selection from an existing single-model measurement directory:

```bash
python -m tplmachine.research.selection MEASUREMENT_ROOT \
  --baseline BASELINE_CANDIDATE_ID --output decision.json
```

This reads existing data and does not start compilation, learning or NPU work.

`tclmachine.prepare_measured_plan` joins selection to `prepare_selected`: the exact
selected files are checked before load and again after loader callbacks; the default
SDK loader checks the actual current environment and deserializes those exact bytes.
Prepared input shape/dtype/stride/device is checked before every invocation.
The complete stored DAG runs, with no performance search, compiler invocation,
implicit padding or CPU tensor arithmetic in forward. A receipt records the
decision and actually invoked artifact hashes. Context exit releases programs.

```python
import tclmachine

with tclmachine.prepare_measured_plan(
    prepared_candidates, retained_observations, actual_environment,
    baseline_id=baseline_id,
) as selected:
    result = selected(*prepared_runtime_tensors)
    receipt = selected.last_execution
```

Inputs here use the **recorded prepared ABI**, including static weight packing.
They are not automatically the original model's arguments. A model-specific adapter
must map those arguments correctly, keep dynamic model computation on the NPU and
revalidate whole-model numerical/state behavior. Ordinary `optimize` is deliberately
not silently redirected into a differently shaped L2 input contract.

`selected.profile_call(*inputs, trace_dir=NEW_DIRECTORY)` collects each invoked
stage under its own official profiler, tags the trace with the known loaded artifact,
and synchronizes inside that profile boundary. It records `selected_execution.json`.
`audit_trace_links` checks invocation order, artifact identity, CPU routes and task
coverage. UID scopes remain local to each program; no forced ATen↔Task 1:1 mapping.
Missing traces remain unknown. Plain host invocation receipts do not prove NPU work.
Custom loaders/profilers are trusted adapters; synthetic tests cannot certify hardware.

The collector adds profiling overhead and is **not** a performance label. Production
latency and model integration need a separate unprofiled acceptance run. The wrapper
source hash is recorded; old candidate timings do not establish its new call overhead.

## Real retained-data replay (no new NPU experiments)

[history.json](validation/selection-20261108/history.json) replays 18 comparable
whole/partitioned L2 input groups. Different bindings remain different groups;
this is not a count of independent model architectures.

| Existing workload | Baseline → selected programs | Retained whole-region mean |
|---|---|---|
| SmolLM-135M gated MLP case | 1 → 1, packed gate | 226.8 → 111.1 µs |
| Qwen2-0.5B gated MLP case | 1 → 4, split output projection | 319.0 → 155.4 µs |
| ResNet-152 Conv/BN case | 3 → 3, folded BN | 165.7 → 127.8 µs |

The selector retained the baseline in the other 15 groups at the 5% gain threshold.
The four-program winner is a concrete counterexample to always fusing. One-program
variants also differ substantially: program count alone is not a cost model.
These are counterfactual choices among existing measurements, **not new achieved
whole-model speedups**. This uses the labels to pick winners and is not an independent
test of the learned ranker. Seven groups lacked a baseline; one lacked both topologies.

## Hardware batch validation, 2026-11-08

User authorization resumed small experiments. These supersede the earlier
offline-only status; historical replay numbers above remain historical replay.

`tests/validate_selected_runtime.py` compiles three alternatives for BF16 gated
MLP `[1,128]`, intermediate width 256, fusion8, `MeshKind.Single()`, CPU fallback
disabled. The existing scheduler drains the bounded CPU compilation jobs before
exclusive NPU measurement. All three alternatives passed the immutable numerical,
intermediate, trace and statistical admission gates. Preparation plus candidate
measurement took 20.11s, including compilation, not 20s of inference.

The selected-region mean was 76.43→72.59µs (5.01% reduction, packed gate). We then
loaded those exact bytes with the new default SDK loader and embedded them into a
**complete two-block tied-weight synthetic model**, with static weight packing/H2D
only at preparation. Two different dynamic inputs passed the double-accumulation
oracle with explicit BF16 boundaries. This is not full pretrained-Qwen validation.
The baseline, selected and three-program partitioned control each traced every
stage in both blocks: **5 unique program artifacts, 10 traced invocations, 20 SDK
task events, 0 uncovered graphs, 0 observed CPU routes within these collectors**.
There is no 1:1 ATen-to-hardware-kernel mapping or physical fusion assertion.

Final 30-block resident-input/completed-output measurements rotate case order;
each pilot chooses a fixed repetition count targeting 40ms per block. They exclude
compile/load/static packing/H2D/profiling/D2H and include Python dispatch and stream
completion. Every case holds 192KiB of logical static weights; physical HBM is not
measured by this experiment.

| Complete small model | Mean latency | Timed model calls |
|---|---:|---:|
| Baseline |172.19µs|6390|
| Packed selected plan |164.99µs|7200|
| Three-program partitioned control |296.76µs|4020|

The final whole-model improvement was 4.18%; a previous longer-block replay was
3.58%. Both are below the 5% deployment threshold. The runner therefore reports
**`retain_baseline`**, although numerical and execution checks passed. This is an
observed mean comparison, not a global optimum or a significance claim. A region
gain does not automatically authorize a whole-model replacement.

Reproduction, from this checkout using the installed SDK interpreter and a
compatible FXBEX checkout (the measured server adapter is
`/root/TPLMachine/current/fxbex`):

```bash
PYTHONPATH=.:/root/TPLMachine/current python tests/validate_selected_runtime.py \
  --output /root/TPLMachine/reports/selection-NEW
# Reuse the exact current-scope prepared files without recompilation:
PYTHONPATH=.:/root/TPLMachine/current python tests/validate_selected_runtime.py \
  --prepared-run /root/TPLMachine/reports/selection-NEW/measurements \
  --output /root/TPLMachine/reports/selection-RECHECK
```

Use an unoccupied NPU and new output directories. Runtime verifies current SDK and
source scope; do not fake old scope to bypass stale-measurement rejection. For an
SSH-independent run, use `python -m tplmachine.research.jobs start JOB -- COMMAND`,
then `python -m tplmachine.research.jobs wait JOB`: kernel events, not LLM polling.
Read `summary.json`; inspect only the first failure receipt when necessary.

### Native dispatcher observation

[Native probe](NATIVE_BUCKET_PROBE.md) ran genuine pinned Qwen3-8B weights through
the official LLM engine with the original FXB and two isolated manifest-only
ablations. All original EDF bytes were preserved. All three tiny generations
returned. The official profiler produced 146 NPU task events inside each recorded
generation window on `ClusterId(npu2pe0-3)` (native bundle's four-PE execution,
distinct from the Torch fusion8 experiment).

| Native manifest | Request-window Tokenwise task sizes | Result |
|---|---|---|
| Original |128×37, 1×37|returned|
| Remove first_tokenwise size 1024 |128×37, 1×37|returned|
| Remove first_tokenwise size 1 |128×37, 2×37|returned|

Thus exact-entry-only dispatch is falsified in this configuration: removing size 1
caused observed device tokenwise size 2. Merely deleting an unused 1024 entry did
not change this tiny request. The trace fields include positive device cycles,
NPU category, device ID and absolute span timestamps; host `Stream::launch` alone
is excluded. All cases also recorded 36 attention tasks for `(1,128,0)` and 36 for
`(1,1024,1023)`; these mean batch/attention/KV bucket labels, not EDF filenames.
An 11-token prompt therefore did not simply use the smallest tokenwise size that
fits its length. Scheduler policy/phase constraints also matter.

**Hypothesis:** a compatible common larger bucket can be composed after the smaller
one disappears. `FirstFitComposer::compose` is an observed host span name, not
proof of its implementation. Exact EDF file/hash attribution, general tie-breaking
and default profile-guided ranking remain unknown. The probe disabled
profile-guided decode batching to avoid a startup sweep; it did not measure that
optimizer or prove model-wide absence of CPU operations. Two forced output tokens
test dispatch, not language quality. Native whole-generation times~38.6–39.6ms
were profiled one-off observations, not clean latency benchmark labels.

### Evidence and recovered runner failures

- Small-model results: [summary](validation/runtime-selection-20261108/summary.json),
  [sealed decision](validation/runtime-selection-20261108/decision.json),
  [unprofiled blocks](validation/runtime-selection-20261108/repeated_blocks.json).
- Native request-window counts and SHA256s:
  [trace summary](validation/runtime-selection-20261108/native_bucket_trace_summary.json).
- Durable remote raw traces, errors and receipts:
  `/root/TPLMachine/reports/selected-runtime-20261108-{v2,v3,final}` and
  `/root/TPLMachine/reports/native-bucket-20261108`.
  Disposable modified FXBs stay under `/root/.cache/TCLMachine/native-bucket-20261108-v2`.
- Initial import failed because `/root/FXBEX/fxbex/settings.py` on that server
  lacked `npu_lock`, while the known compatible adapter in
  `/root/TPLMachine/current/fxbex` supplies it. The test pins that adapter path;
  this does not establish that the current GitHub FXBEX API lacks the function.
- Initial ZIP preparation reused `ZipInfo` objects, and destination writes mutated
  source offsets (`BadZipFile: Bad magic number for file header`). Copying each
  `ZipInfo` fixes this. A real multi-member ZIP regression check now tests source
  preservation, both ablations, trace filtering and offline re-summarization.

## Remaining boundaries

- New binding/trace integration is hardware-validated for the complete small model
  above, including a multi-program path. Full pretrained-Qwen integration with this
  selector, multi-turn/state handling and an independently measured deployment win
  remain separate model-adapter acceptance work.
- Native Furiosa-LLM automatic EDF/bucket selection has not been intercepted or replaced.
  Exporting a custom plan into its execution engine remains the separate FXB bridge task.
- General arbitrary-region graph fusion, dynamic bucket routing, KV/state transitions,
  and a global optimum across whole models are not implemented by this change.
- New graphs may lack measured alternatives; use the verified baseline or return a gap,
  never label predicted latency or generated TCL as NPU acceptance.
