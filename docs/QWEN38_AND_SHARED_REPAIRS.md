# Qwen3.8 feature probe and shared inference repairs — 2026-11-10

The user retained the 20B parameter cap. The smallest model found in the official
Qwen3.8 collection is Qwen/Qwen3.8-27B (27,781,427,952 parameters). No checkpoint
weights were downloaded or loaded. Only its config at revision
`37561816e66b5b9153b1b64c10968c18c1e6f4a0` was read. These are synthetic small
feature tests, **not Qwen3.8 model acceptance, generation quality or throughput**.

Its actual config declares `model_type=qwen3_5` and
`Qwen3_5ForConditionalGeneration`; the fixture uses those installed Transformers
implementation classes. Production support decisions do not branch on model IDs.

| Source-sized feature | Result | Evidence |
|---|---|---|
| RMSNorm, BF16 [1,8,5120] | passed | CPU reference + 5 changed-input repeats + official tasks |
| Gated RMSNorm, two BF16 [1,48,128] inputs | passed | CPU reference + 5 repeats + official tasks |
| Partial rotary, Q [1,24,8,256], K [1,4,8,256], factors [1,8,64] | blocked | SDK lowering rejects a non-tile Primitive Add |

Partial rotary dimension is the config's `256 * 0.25 = 64`, not the whole head.
The first probe's full-head rotary and a too-narrow `::Task::` event-name test
were harness limitations, preserved in the v1 report and excluded from accepted
results. v2 reuses `tplmachine.evidence.coverage`, which handles the observed
`npu2::Task` UID records. The two accepted features each show 2 physical Task
records for one invocation; they are not two graphs/kernels. CPU routes observed: 0.
Numerical tolerance: atol/rtol .025. Warm completed host call medians were
0.382/0.472 ms; they include transfers and are not pure device or model timings.
SDK compilation time can include its existing cache hits.

Reproducer: `tests/hardware/probe_config_features.py --config ORIGINAL_CONFIG
--out NEW_DIRECTORY`. Source config is not modified. Each local failure writes
its own traceback and the loop continues. No compiler patch, SDK upgrade or REA
was needed. The partial-rotary failure is retained for a dedicated layout/TCL
repair; the fixture is not a new runtime selector.

## Shared fixes applied

1. **Frozen embedding attributes.** `padding_idx`, `scale_grad_by_freq` and
   `sparse` affect backward behavior. Valid static attributes are admitted after
   the existing frozen-inference guard. A padding row is not silently zeroed:
   deliberately nonzero row values were preserved on CPU and NPU. Integer
   inputs remain int32 and out-of-range indices are still rejected before launch.
2. **Eval dropout identity.** Only static `train=False` with a legal probability
   is eliminated through public `ExportedProgram.run_decompositions`, keeping
   graph/signature bindings consistent. Training or unknown dropout remains.
   No global monkey patch or model-name exception was introduced.

20 focused producer/capture tests pass. The actual native FXB lookup/projection
test passed rank1 and rank2 inputs, 10 changed inputs each, nonzero padding row,
3 correlated NPU steps each and zero observed CPU routes. Tests live in
`tests/hardware/validate_embedding_execution.py`.

## Existing issue reruns

The existing hf-librarian collector reused immutable cached checkpoints, same
SDK and inputs for MiniLM, LFM2-350M and Whisper tiny. No HF weight download or
cache deletion was needed. Its completion event returned after all three cases.

| TCLMachine issue | Old gaps → new gaps | First remaining blocker |
|---|---:|---|
| #3 MiniLM | 145 → 117 | static slice/position layout |
| #2 LFM2 | 918 → 887 | arange (embedding guard resolved) |
| #7 Whisper | 289 → 240 | conv1d |

These are **TCLMachine preflight gaps, not SDK unsupported-op counts**. Public
export normalization can remove or canonicalize several kinds of node; absent
gap kinds do not mean new NPU kernels were written for them. The full models
still stopped before execution; their CPU fallback status remains unknown.
The issues must stay open until full numerical/reload/trace acceptance passes.

Compact evidence: `docs/validation/qwen38-features-20261110.json` and
`shared-inference-repair-20261110.json`. Raw evidence remains on server5:

- `/root/fxbx_tclmachine_test/qwen38-features-v2/`
- `/root/fxbx_tclmachine_test/inference-attrs/`
- `/root/.cache/hf-librarian/static-failures/20261110-inference-attrs/`

Next: repair the bounded slice/layout, arange and conv1d families independently;
retry affected models only. Do not close an entire model issue because its first
blocker disappeared. No full 27B load without a new explicit size-policy decision.
