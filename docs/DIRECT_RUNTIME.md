# Direct model preparation

`tclmachine.prepare_model_direct(model, example_inputs, artifact_root=...)` adds
an explicit model-level path using the installed official Furiosa Torch compiler.
It does not use the native FXB architecture registry. It exports the static model,
applies the existing public inference decompositions (plus norm/BatchNorm routes),
compiles the whole graph with CPU fallback disabled, retains the genuine SDK
Runnable serialization in TCLMachine's artifact directory, uploads external state
and returns a context-managed callable. It does not automatically synthesize TCL
for arbitrary missing operations or tune candidates. Existing `optimize` and
`prepare_region` APIs retain their narrower prepared-TCL contracts.

Inputs are flat CPU tensor arguments with fixed shape/dtype/stride. Parameters
must be frozen for inference. Outputs are flat CPU tensors returned after device
completion; transfer time belongs to call latency. The context must remain open
for repeated calls. Closing drops device program and weights; worker process exit
is the final resource boundary for tests.

Saved files are `runnable/<contract-identity>/model.runnable` and `contract.json`,
with SDK/source/binding and binary hashes. Existing conflicting bytes fail instead
of being overwritten. The files are independent of internal compiler cache. They
are SDK Runnable serialization, not an EDF or native FXB. Direct preparation still
starts from the original model; standalone artifact reload is not claimed.

Initial Server25 examples and measurements were maintained under
`/root/TCLMachine_test`, with source in `src/`, `example_minilm.py`, `run_model.py`,
`run_suite.py`, `report.py`, and retained per-trial results. MiniLM FP32 batch1
sequence16 passed CPU-oracle, alternate input, ten repeats and official Task trace
checks. Other tested models have explicit first compiler errors; this API does not
promise universal model support. Tests serialize NPU work; callers must coordinate
exclusive device access. The direct API itself does not provide a global scheduler.

For bounded CPU preparation cohorts, `defer_device=True` compiles/retains without
allocating the NPU. Call `.activate()` before measuring; first invocation also
activates lazily. Device preparation and queue waits are outside warm latency.
The public entrypoint forwards these options and closed runtimes cannot reactivate.

The inference table includes compensated log1p, FP32 accumulation for low-precision
mean, and two-pass LayerNorm. BF16-only parameter models allow the SDK's default
parameter casting; FP32 parameters remain strict and all-activation casting stays
disabled. `report['compiler_policy']` records the decision; it is not CPU fallback.
`spatial_convolutions=True` is an explicit experimental static Conv2d rewrite;
CPU/compile checks alone do not qualify its NPU execution or full-model quality.

Current validation runs on **server5**, at `/root/TCLMachine_test`; server25's
external inference service is left alone. Source for the bounded compile cohort,
feature diagnosis and latest-result report is in `examples/direct_validation/`.
The server root and interpreter paths in these scripts are explicit deployment
examples, not portable package defaults. See `docs/DIRECT_REPAIR_STATUS.md` for
accepted configurations and remaining failures.
The compiler success of a new model is distinct from NPU numerical/trace acceptance.

`partition_size=32` enables a bounded diagnostic split into official SDK Runnables.
It rejects tensor computation in the orchestration graph, retains each part's
contract, and records the first failing part's operators/shapes/source. It is
experimental, not an automatic CPU fallback or qualified full-model route. A
successful tiny partition control does not validate an unrelated model's parts.
`cast_all_activations=True` is likewise an explicit BF16 diagnostic option;
all-activation casting remains off by default and FP32 models reject this option.

Numeric-to-bool copies can be lowered to `x != 0`, including NaNs and signed zero.
The experimental spatial path keeps native pooling. A standalone values-only
pooling candidate is retained for diagnosis but SDK 2026.4 rejects its nonzero
padding, so it is not applied to model graphs. No
decomposition, compile receipt or retained file alone establishes NPU execution.
