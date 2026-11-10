# Shared rule repair checkpoint

**Historical checkpoint.** The elementary/reduction/LayerNorm and K3 Conv1d
follow-up is recorded in [semantic-family progress](SEMANTIC_FAMILY_PROGRESS_20261110.md).
Its new evidence supersedes the missing-family/Conv1d status below; the original
failures remain here for reproducibility.

**Six compute feature cases passed NPU acceptance; int64 layout and K3 Conv1d
remain compiler-blocked, and no full-model success is established.**

## Reuse before special kernels

- One pointwise family handles arithmetic and explicit BF16/FP32 conversion.
  `aten.to.dtype` and `_to_copy` normalize into the same cast contract.
- One layout family handles slice/view/reshape/expand/select/permutation;
  transpose normalizes to permutation. Contiguous size-one-axis strides are
  address-equivalent and may use the canonical dense value contract. Truly
  noncontiguous input and observable view/mutation guards remain.
- Check static metadata assertions on every capture path, not only grad-wrapper
  or dropout paths. Never erase mismatched/dynamic/unknown assertions.
- Internal exact integer `+0`, `-0`, `*1` identities reuse their input. Floating
  signed-zero arithmetic and direct ExportedProgram output names are preserved.
- Exact, closed partial rotate-half patterns use a common BF16 TCL kernel.
  Source Q/K geometry [1,24/4,8,256], rotary prefix64, is feature-only coverage;
  no full 27B model is loaded.
- Static arange uses genuine zero-input EDFs with the matching fxbX consumer.
  Prepared constants are separate from NPU compute coverage. Caller mutation
  cannot corrupt resident constant results; logical admission counts them.

## Automated verification

BF16→FP32 and FP32→BF16 each passed five changed inputs, CPU comparisons at zero
tolerance (including NaN/Inf/rounding-boundary samples), and official NPU Tasks.
Two partial-RoPE shapes, FP32 singleton slice and FP32 transpose each passed five
changed inputs with exact CPU comparisons and correlated NPU evidence. These are
six compute graphs in this batch; physical Task events are not a graph count.
Two arange dtypes passed prepared-value acceptance and are not added to that six.

Feature-group wall times: casts4.69s; shared RoPE/layout/constants15.61s. These are
qualification times, not device latency or model speedups. The seven-model v2
cohort took87.88s; the final affected three-model cohort took68.29s. All used
cached checkpoints and unchanged SDK2026.4/fusion8/Single; no HF weights downloaded.
No CPU model fallback was used to pass feature acceptance.

See `docs/validation/shared-rule-models-20261110.json` for per-model results and
first failures. Metadata preflight gaps improved relative to the previous common
inference checkpoint: MiniLM117→79, LFM2 887→477, Whisper240→132. These are missing
producer-rule nodes, **not verified NPU operator counts**. Some newly generated
candidates still fail later compilation. All seven models remain blocked.

## Confirmed unresolved conditions

| Family | Observed failure | Next bounded implementation target |
|---|---|---|
| int64 layout | Slice reaches cdfg then `unlowered operator`; transpose rejects raw_i64 TensorOperation | bit-preserving index/layout representation or proven bounded integer conversion; never FP32 coercion |
| K3 Conv1d | masked in-bounds gather + explicit packing/contraction rejected `there is no axis inside the row to pad`; also reproduced with aligned16-channel input | isolate gather/packing/contraction separately and reuse the installed official spatial implementation where applicable |
| Integer pointwise/scalars | rule family still restricts non-identity arithmetic to BF16/FP32 | common integer/scalar contract with range/overflow semantics |
| Reduction/nonlinearity | mean/sum/rsqrt/GELU families still missing in native-plan lowering | shared reduction/nonlinearity generators, public decomposition first |
| Dense/strided boundaries | SegFormer fails binding before operator preflight | value/alias/stride contract investigation, not a new per-model kernel |

The int64 and Conv1d emitters are **candidates, not qualified implementations**.
Do not promote them or advertise entire models merely because preflight accepts
the metadata. No model-name exception, config rename, SDK upgrade or REA was used.

CPU regression:54 producer/capture/layout/auditor/cache tests passed. The fxbX
execution/API suite passed24 tests. No LLM/Codex SDK was called per shape or seed.

## Mechanical follow-up

`failure-groups.json` retains every group; the bounded preflight summary is not
the full backlog. `python -m tplmachine.research.repair_queue --campaign ROOT
--out QUEUE.json --limit 3` produces a resumable ledger. Operator/reason groups
are triage hypotheses, not independent proven root causes. Upstream missing
bindings are diagnosed separately; scatter/copy is not ranked as an easy slice.
Local compiler rejection caching is keyed by exact source, SDK/compiler, shape,
dtype and attributes. Changed contracts retry; environment failures are not cached.

Representative signatures and property checks remain the default; do not try
all operator×dtype×rank×shape combinations. First implement common semantic
families; reserve isolated custom kernels for explicit unusual semantics.
