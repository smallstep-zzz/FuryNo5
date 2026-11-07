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
| Native dispatch likely uses phase/bucket/shape/resource compatibility over prepared choices | Working hypothesis consistent with precompiled buckets; exact search/data structure unverified |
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

## Remaining boundaries

- No new NPU experiments were resumed. New binding/trace integration has offline
  tests; actual end-to-end selected-plan execution must still be validated on hardware.
- Native Furiosa-LLM automatic EDF/bucket selection has not been intercepted or replaced.
  Exporting a custom plan into its execution engine remains the separate FXB bridge task.
- General arbitrary-region graph fusion, dynamic bucket routing, KV/state transitions,
  and a global optimum across whole models are not implemented by this change.
- New graphs may lack measured alternatives; use the verified baseline or return a gap,
  never label predicted latency or generated TCL as NPU acceptance.
