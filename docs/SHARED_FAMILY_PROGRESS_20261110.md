# Model-frequency-driven shared rules

**Follow-up common mechanisms and actual native-FXB reloads are recorded in [the newer report](COMMON_MECHANISM_REPAIR_20261110.md). Whole Whisper remains blocked by LayerNorm rounding.**

Earlier stage: nine additional feature contracts passed actual NPU and numerical
checks on servers5/25. Qwen0.8B metadata gaps fell909→855 and LFM2 227→217.
The596-step Whisper replay below is execution evidence, not numerical acceptance.

No model-name production branches, SDK upgrades, CPU inference fallbacks or new
model downloads were introduced. Both servers use Torch2.10.0+cpu,
furiosa-torch/tcc2026.4.0, fusion8/Single. Server25 was empty when inspected;
no service had to be terminated. Server3 was not used.

## Follow-up: causal depthwise convolution and legal strided views

Five additional capture→native-FXB→reload feature contracts passed on servers5/25;
all six required compute steps had official NPU Task evidence, unknown0 and SDK
CPU routes0. This is feature acceptance, not complete LFM2/Qwen model support.
[Bounded evidence](validation/shared-families-20261110/causal-depthwise-view.json)
retains shapes, source hashes, timings and raw-trace locations.

- Causal depthwise Conv1d now shares the existing public-TCL compiler: BF16,
  C=O=groups≥2, K3/4, padding K−1, stride/dilation1, T≥2. In-bounds gathers and
  selected zero padding preserve NaN/Inf semantics. The previous dense K3/pad1
  route is unchanged. Actual observed C1024/K3 and C6144/K4 contracts and a
  strided C1024 input passed five changed-input calls each, bitwise against CPU.
  Strided packing is an explicit NPU layout step, not host tensor arithmetic.
  C1/T1 and packing over128MiB remain rejected after small compiler-boundary tests.
- Legal noncontiguous `view`/`_unsafe_view` can reuse value-order reshape inside
  an already closed layout region. Public meta-tensor `.view` proves shape,
  relevant strides, dtype and storage offset before admission. External strided
  inputs, escaping aliases, incompatible metadata and fanout remain guarded.
  Two BF16 split/view patterns passed four calls each, including NaN/Inf/signed0.
- The shared CPU regression set passed31 tests on the installed Torch2.10 SDK.
  Two separate small Conv1d controls also passed12 changed-input calls, two
  runtime loads and nonfinite padding checks; they are not extra full models.

Observed warm wrapper-call durations for the three Conv1d feature tests were
approximately0.54–0.76ms after the first call. These include transfers/host work;
they are not isolated kernel benchmarks or a model speedup comparison.

### Whisper: arithmetic contract, not missing CPU/NPU routing evidence

[Follow-up numerical evidence](validation/shared-families-20261110/whisper-fma-blocker.json)
separates these established results from an unverified replacement kernel:

1. Reproducing the public Torch2.10 AVX2 BF16 Welford ordering and two fused
   multiply-add roundings gives **0 differing logits /51865** in a CPU-only
   whole-fixture check. The original22 captured LayerNorm inputs also match
   all5,188,992 BF16 output values bitwise. A width-based research prototype is
   retained in `tests/hardware/public_welford_prototype.py`; it is never imported
   by production normalization or executed as CPU model fallback.
2. Across68 additional CPU shape/input cases, all BF16 outputs match, but9 FP32
   rstd values differ by one ULP. The prototype does not promise arbitrary-host
   bitwise parity. Native implementation reference: public PyTorch2.10
   [LayerNorm](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cpu/layer_norm_kernel.cpp)
   and [row moments](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/cpu/moments_utils.h).
3. Statistics alone are insufficient. The ordinary multiply/add variant fails
   12,868 logits and is rejected. Direct FX expansion creates307 nodes/199
   admission gaps at width384, versus25 admitted nodes for the current two-pass
   rule. That expansion is not enabled or sent to a full-model compile.
4. A fresh official native-LayerNorm probe bypassing our normalization fails
   at **DFG import**, before NPU execution: `Not importable for all cases,
   native_layer_norm`, BF16 `[1,16,384]`, fusion8/Single/fallbackFalse.
5. A discriminating FP32 NPU control confirms that separate TCL multiply/add
   instructions are **not** FMA: `(1+2^-23)*(1-2^-23)-1` returns0 instead of
   `-2^-46`, with2 official Tasks and0 CPU routes. Four additional guessed FMA
   spellings fail parsing; this does not establish absence from every SDK API.
6. The installed public `tcl.visa.from_rust`/`visa.call` bridge exists. Its tiny
   Rust probe stops at missing host `cc`/CRT, not at NPU execution. The inspected
   `FpTernaryOp::FmaF` overload supports an immediate operand; a three-dynamic-
   tensor FMA route remains unverified. No SDK/system changes were made.

The next arithmetic blocker is a shared NPU LayerNorm/FMA implementation that
preserves the original rounding contract. Until a small original-reference
test passes, keep the fast CPU normalization gate and avoid another hour-long
whole-Whisper compile. The retained596-step NPU replay is not numerical acceptance.

## Common mechanisms, not one kernel per failing node

The follow-up [int32 evidence](validation/shared-families-20261110/mixed-int32.json)
adds four NPU-qualified signatures: explicit int32→BF16, int32→FP32 and mixed
int32 multiplication with BF16/FP32. All16 calls match CPU bitwise;32 official
Task events, unknown0 and SDK CPU routes0. The actual BF16 mask shape is
`[1,16,1024] × [1,16,1]`. The combined related CPU suite passes58 tests.

Integer inputs use public VE `to_f31`, with an explicit common-dtype write before
mixed multiplication. This preserves integer→BF16 rounding before arithmetic:
`1.5 × 257` is384 in the qualified nonscalar tensor path, whereas converting
only the final FP32 product gives386. Integer numel1 uses a different Torch CPU
fast path and is rejected;5,244 tail/broadcast CPU cases checked the nonscalar
condition. Integer-only arithmetic, mixed add/sub, bool, and float→integer remain
outside this rule. Int64 numeric casts/mixed arithmetic remain rejected after
the installed compiler refused its read/`to_f31` DFG; no unsafe narrowing is used.

The observed `new_ones/new_zeros/new_full` preparation was checked separately:
the existing metadata-only constant fold already works across unknown runtime
cast/add inputs and changing buffer values. No duplicate constructor code was
added. Static preparation is not counted as NPU model computation.

| Priority evidence | Shared implementation | Qualified scope |
|---|---|---|
| cat fails in3 corpus models/40 nodes | Matching-dtype static concat; pack prefix/axis/suffix, concatenate and restore external ABI | 6 NPU signatures, BF16/FP32, ranks1–5 represented; all bitwise equal including NaN/Inf/signed zero |
| Qwen type_as61 nodes | Reference dtype from metadata; source alone enters existing cast kernel | All4 BF16/FP32 source/target combinations,5 calls each; no implicit model downcast |
| select2268 + target-prefix slice1134 + copy/scatter repeated updates | Existing layout emitter plus new functional-update consumer recognition; copy/select_scatter/unit-step slice_scatter family | Small dense rank3 BF16/FP32 updates passed; actual rank5 FP32 custom-TCL scatter still fails compiler |
| Missing layout aliases and tuple binder | `_unsafe_view` reuses guarded view; `squeeze.dim` reuses reshape; closed static split/getitem becomes ordinary slices | BF16/FP32 view/squeeze and FP32 split passed; aligned BF16 split passed; odd-width BF16 split remains blocked |
| exp72 Qwen nodes | Public VE candidate evaluated, then quarantined in `RESEARCH_TARGETS` | Both dtype probes failed strict subnormal comparison; **not selected by normal lowering** |

Counts are corpus observations and candidate frequency, not independent causes
or universal overload coverage. One graph can expose multiple symptoms of the
same missing downstream binding. All shape/dtype/layout/byte-budget guards and
mutation/escaping-alias restrictions remain. Copy is functional value replacement,
not an in-place mutation implementation. Scatter forbids broadcasting and casts.

`execution_plan.py` registers the concat/functional families centrally. Compiler
cache identity includes their own source module, exact metadata and SDK/compiler.
No generated-source cache can promote a numerically failed candidate.

## Actual NPU validation

[server25.json](validation/shared-families-20261110/server25.json) preserves the
initial failures and subsequent results separately. Raw traces and EDFs remain
in `/root/TCLMachine_test/common-families-20261110/` onserver25.

- Concat6 + structure/update11 + type_as4 + aligned BF16 split1 = **22 distinct
  passed contracts**. Each used5 changed-input calls; repeated audit cases are
  not counted again. All required compute steps had official Task evidence and
  SDK CPU routes0. CPU oracles are outside NPU profiling in the final probes.
- BF16 split `[2,8]→[2,3]+[2,5]` first lost a compile worker. A fresh single-worker
  reproduction produced a deterministic compiler error `self.size(10) % inner_size(4) == 0`.
  The relationship between that error and the first crash is unproven. The
  `[4,4]` partition was separately accepted; it does not repair the odd partition.
- Strict exp comparison exposed zero instead of CPU subnormal outputs around
  exp(-90) (approximately8.2e-40). Default registration was removed rather than
  relaxing tolerances. The research candidate and failing fixture remain.
- All53 related CPU regression tests passed in the final combined order.
  A test-only lazy-import/mock leak was fixed instead of hiding the failure by
  changing test order. These CPU tests are not additional NPU contracts.

## Official SDK route versus EDF export

Custom TCL FP32 rank5 scatter `[1,16,1,64,64]` failed at compiler stage12 with
an inconsistent DRAM-state error. Rank3 reshaping and an extra materialization
attempt did not solve it; the ineffective extra copy was discarded.

The official eager `slice_scatter` passed the same rank5 case exactly with2 NPU
Tasks and no SDK CPU routes. Native `select_scatter` failed with Lowering Deadline
Violation. Its public decomposition `slice_scatter(x,src.unsqueeze(dim),dim,i,i+1)`
passed at indices0,31,-1, with exact CPU agreement and2 Tasks per case. Reusing
profiler contexts initially lost timestamp correlation; fresh processes recovered
the missing evidence. This was an audit issue, not a numerical failure.

This eager success is **not yet an EDF path**. The public compiler's Runnable
serialize/deserialize round-trip passed a tiny add with exact ABI, but those
bytes were rejected by `from_serialized_edf`; no public `serialize_edf` was
available. A `.pyi` advertisement without a runtime function is not a usable
bridge. Direct compilation of the actual rank5 slice also failed. Do not rename
Runnable bytes to EDF or claim native FXB delivery for this route.

## Metadata preparation cost and real-model check

Full FakeTensor replay after every layout boundary became excessive for many
independent view branches. The rewrite now propagates only changed downstream
metadata in topological order, stopping at unchanged shape/dtype/stride/offset
contracts. No real activation values are evaluated. A bounded-work regression
and the original numerical/alias tests cover this change.

The old Qwen CPU preflight exceeded its900s per-case budget; it was left running
to its own completion. The separate incremental run completed in134.15s
(fixture/import4.63s, capture/normalization/preflight126.51s). This is preparation
time, not model inference speed, and the timed-out baseline has no exact latency.

| Model fixture | Prior gaps | Current metadata gaps | Whole-model status |
|---|---:|---:|---|
| MiniLM encoder | 0 | 0 | Prior fixed `[1,16]` BF16 native-FXB proof retained; no new all-length claim |
| Whisper encoder+one-token decoder | 0 | 0 | Full forward traced596/596 compute steps; numerical acceptance failed |
| LFM2-350M | 244 | 217 | Blocked; integer/boolean causal masks and other contracts remain |
| DeiT Tiny | 65 | 63 | Blocked |
| Qwen3.5-0.8B | 7888 | 855 | Blocked; rank5 compile problems remain even beyond metadata gaps |

The [matched-consumer recheck](validation/shared-families-20261110/cohort-next.json)
uses the same pinned cached fixtures and consumer source as the preceding report.
The last step reduces Qwen909→855 and LFM2 227→217; DeiT63, MiniLM0 and Whisper0
metadata gaps remain. None of these counts establish whole-model numerical/NPU
acceptance. The [next repair ledger](validation/shared-families-20261110/repair-queue-next.json)
deduplicates remaining reports into43 operator/reason triage groups, not43 proven
independent bugs.87 related CPU tests passed across the operator/layout/static,
verified-build/cache and preflight-capability suites.

An additional control exposed environment mixing: the new producer with the old
installed consumer showed3 MiniLM gaps, whereas both old and new producers with
the matched consumer showed0. The missing capability was
`ExecutionFXB.supports_frozen_buffer_guards`, not a new gather rule. Preflight
now records loaded producer/consumer paths, SHA256 and capability presence/value;
its static-preparation report counts consumer-capability deferrals separately.
No admission gate was weakened and no duplicate static-gather implementation
was added.

Server5's `/root/fxbx_tclmachine_test/env.sh` and `_common.py` now select the
validated producer through `/root/TCLMachine` and consumer through `/root/fxbX`.
The previous two files are retained with `.before-common-20261110` suffixes.
The aliases point to immutable source snapshots; `/root/TPLMachine`, training
data, existing global packages and SDK installations were preserved. Verify a
manual shell with `source /root/fxbx_tclmachine_test/env.sh` before invoking its
samples. This environment activation is not a claim that blocked models pass.

[cohort.json](validation/shared-families-20261110/cohort.json) holds provenance,
original/updated case results, timings and first failures. More reason groups
can appear as dependencies are exposed; that is not a count of independent bugs.

Whisper compiled80 unique EDFs (77 compute +3 preparation) into599 execution
steps. Compilation took3826.61s; first full replay confirmed all596 compute
steps, unknown0 and SDK CPU routes0. However15/51865 logits exceeded unchanged
atol.03/rtol.02 (max reported absolute difference.04296875). The FXB is retained
as an unqualified candidate, not a published verified model. Original/saved CPU
outputs match bitwise; a reproduced normalized CPU graph already fails the same
gate (41 elements,maxabs.0625). Normalization/decomposition error is therefore
present before NPU, but its precise operation is still being localized using
retained EDFs; no full recompile or tolerance relaxation is needed for diagnosis.

[Bounded diagnosis](validation/shared-families-20261110/whisper-diagnosis.json)
completed599 retained steps with1198 Tasks, zero runtime CPU routes and zero
compiler attempts. NPU versus normalized CPU passed the output gate, while
NPU versus original CPU retained15 failures. The first global gate failure was
encoder LayerNorm step51 (`mul_10`); that step's local CPU calculation on actual
NPU inputs was bitwise exact. Of599 local checks,576 passed and23 remained
unknown due budgets/boundary mapping; do not claim all kernels locally proved.

Raw export and empty decomposition preserved the original CPU output bitwise;
LayerNorm normalization alone introduced the failures, preserving all65 Linear
ops. Three CPU-only alternative arithmetic forms worsened the gate and were
rejected (1209/1808/8501 failures). No unverified variant was integrated.

`build_verified_model` now checks source CPU versus normalized CPU **before any
compilation**, using the caller's unchanged gate, then reuses the captured
program. It records a normalization failure and never publishes a final FXB.
The real Whisper [guard probe](validation/shared-families-20261110/normalization-guard.json)
blocked in2.64s with compiler calls0. This first-example check does not replace
independent changed-input/state/reset NPU qualification. The failed original
candidate remains available only for diagnosis.

The mechanical repair queue now defaults to observed model breadth, then direct
occurrence frequency, then heuristic ease. Repeated shape cases with the same
`identity.model_id` count as one model. Missing provenance is explicitly treated
as separate fixture identities. The retained5-model queue has45 triage groups,
not45 established independent causes.

## Reproduce without model downloads

Run CPU tests with matching consumer/source and the installed SDK environment.
Use the hardware probes serially per card; compile preparation may be parallel.

```bash
python tests/hardware/probe_concat_family.py --out /new/concat
python tests/hardware/probe_unary_conversion.py --operation type_as --out /new/type_as
python tests/hardware/probe_common_structures.py --cases view_bfloat16 squeeze_float32 \
  split_aligned_bfloat16 split_float32 copy_float32 select_bfloat16 slice_float32 --out /new/structures
python tests/hardware/probe_official_updates.py --operation select_via_slice_scatter \
  --index=-1 --out /new/official-last-index
```

`probe_unary_conversion.py --operation exp` explicitly enables the research
candidate and is expected to expose the unresolved strict numerical gate.
The default structure probe retains the odd BF16 split regression too.
Whisper job path onserver5 is `/root/fxbx_tclmachine_test/whisper-native-qualification-job`;
`jobs wait JOB` receives its completion event. Its result is now a numerical
failure receipt. No active compilation was stopped.
