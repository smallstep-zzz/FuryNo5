# SAM 3.1 and decision-model boundaries on RNGD

## SAM 3.1 FP32 LayerNorm

The saved PyTorch 2.10 CPU implementation dispatches LayerNorm to the
eight-lane AVX2 path on the test host. Its row moments use ordered Welford
updates, stack merges and per-lane merges. The CPU oracle matched the
native mean, reciprocal standard deviation, FP32 output and BF16-rounded
output for all 65 original-frame captures (345,047,040 output values).
Separately disabling fusion at any of six FMA sites changed the FP32 result.

The opt-in ordered device runner uses the same update order, processes
independent full chunks in parallel and uses the public compensated FP32
FMA EDF. The first failure was the rounding of the hardware square root.
For one captured row the returned root was `0x3e4c8d8f` and the CPU root
was `0x3e4c8d90`. A compensated residual correction before reciprocal
matched the rounded CPU result for all 336,960 captured scales. The
unrefined square root differed in 3,233 cases, with 2,859 differences in
reciprocal standard deviation.

On SDK 2026.4.0, the corrected first LayerNorm matched mean, variance, scale,
FP32 output and BF16-rounded output for the original `[5184,1024]`
activation, using the actual affine weights. Official Tasks covered all
FMA sites and square-root correction, with zero CPU route events and
fallback disabled. The cold profiled call took 17.32 s and recorded 540
Task events. The research runner's compensated arithmetic is qualified
only within the tested input distribution. No automatic FXB selection
has been added.

The next FP32 Q/K/V projection was tested on eight original activation
rows and the full 3,072 output channels. Its split FP32 matmul and bias
add ran with 2/2 NPU steps and no fallback, with maximum absolute error
1.91e-6 and zero FP32 tolerance violations. Five BF16-rounded values
differed from native `addmm`. The BF16 MLP source uses affine rounding
before GELU. The CPU check on eight real rows and all 4,736 channels was
bit-exact with that boundary. The direct BF16 device compiler reached
its 160 s limit for the full projection and 155 s for a 592-channel
band. An alternative FP32 vector path used eight reusable bands and
explicit BF16 rounding before GELU. It compiled in 7.50 s, with 5/5 NPU
stages and zero CPU routes. Five BF16 affine values and 64 GELU outputs
differed bitwise, with maximum absolute errors of 0.0009765625 and
0.00048828125 respectively. Both projection probes remain experiments.

Before the final FMA adjustment, both 1008 × 1008 frame runs had
bit-identical final feature maps (three per frame). All 130 LayerNorm
calls had a correlated NPU Task. The horizontal flip exposed 184 FP32
differences in the last LayerNorm and zero differences after BF16
rounding. The strict operator-level check therefore failed. The first
difference came from the 12th Welford chunk-mean update at row 1787.
For the FP32 triple below, rounding the intermediate compensation
erased the bit that distinguishes a midpoint from a value just beyond it.

```text
addend = -0.3242703080177307
left = 0.0833333358168602
right = 1.7881393432617188e-07
expected = -0.3242702782154083
```

Retaining that bit by rounding the compensation to odd matched the
isolated failure and five other controls in a 2,048-element RNGD probe.
The EDF compiled in 0.84 s. All six calls had Tasks and zero CPU routes.
The ordered runner uses this correction at the chunk-mean site only.
The tested arithmetic domain is finite normal intermediates.
See [the authors' round-to-odd analysis](https://guillaume.melquiond.fr/doc/05-imacs17_1-article.pdf).

The final hybrid check passed on server 5. All 130 LayerNorm calls
had correlated NPU Tasks and zero CPU fallback events. FP32 bit
differences fell from 184 to zero. BF16 differences remained zero.
The six final feature maps again matched exactly at the original
`atol=0.02, rtol=0.02` and bit for bit. Warm LayerNorm call time,
including transfers and trace, had a median of 211.6 ms. The six
research EDFs took 4.63 s to prepare. Outside LayerNorm the encoder
ran on CPU in this diagnostic. Layout checks for permute and tile are
recorded in [the capture report](SAM31_CAPTURE_20261112.md).

## Decision-model results

| Model | Verified boundary | Remaining whole-model gap |
| --- | --- | --- |
| Julia-1 | Actual FP32 `[256000,384]` table with checked int32 IDs from the original 40-token case. Two RNGD calls matched bit for bit. An out-of-range ID was rejected before execution. Build took 2.05 s. | Updated preflight reports 359 unresolved nodes. The first is the ModernBERT boolean mask conversion. |
| JEV-9B | Actual FP32 LoRA B `[4096,16]` with a 34-row projection. FP32 delta and BF16 residual output are separate boundaries. Three calls matched bit for bit, and 6/6 plan steps had Tasks. | The isolated projection was packaged and executed. Whole-model FXB and logits remain unverified. |
| Laya Typed-Decisions | Actual FP32 `[50368,1024]` runtime table and a 48-token request. The FP16 checkpoint was widened exactly as in the CPU loader. Two RNGD calls matched bit for bit. Build took 1.09 s. | Updated preflight reports 462 unresolved nodes. The first is the same ModernBERT mask conversion. The old server-3 job's termination is unknown. |

The planner accepts FP32 tables and preserves the output dtype. External
host inputs use checked int32 token IDs. The execution plan checks the
range again before upload. The complete Julia and Laya CPU decision
outputs were bit-identical after input narrowing. The isolated inverted
integer mask at 40 and 48 tokens also ran via official SDK comparison,
with 4 Tasks and zero CPU routes at each size. That probe covers the
inverted numeric mask used in the direct path. It does not qualify the
full ModernBERT mask construction or attention.

The JEV fix reuses the existing layout and FP32 contraction rules and
recognizes static `aten.numpy_T` as an axis reversal. Its isolated
FXB took 140.65 s to build, and its child peak RSS was about 1.42 GiB.
The repeated requests took approximately 0.89–1.06 ms including transfers.

## Reproduction

Server 5 retains SAM activations and traces under
`/root/.cache/sam31-layout-norm-zEEZZ4`, the final hybrid receipt in
`hybrid-odd/summary.json` under that directory, and the Julia build under
`/root/.cache/julia-embedding-iuKLvF`. Server 25 retains JEV, Julia replay
and SAM scale probes under `/root/.cache/jev-projection-G8VGmV`.
Laya receipts are under `/root/.cache/laya-boundary-fCEEMy`.

```bash
python tests/hardware/probe_sam_fp32_norm_reference.py FIXTURES --all --rows 0
python tests/hardware/probe_sam_fp32_norm_device.py prepare NEW_KERNEL_DIR --rows 5184
python tests/hardware/probe_sam_fp32_norm_device.py run NEW_KERNEL_DIR --rows 5184 --fixture FIXTURES/norm-00.pt
python tests/hardware/probe_sam_fp32_norm_hybrid.py SNAPSHOT FRAME NEW_KERNEL_DIR NEW_REPORT_DIR
python tests/hardware/probe_fp32_embedding.py CHECKPOINT WEIGHT_KEY INPUTS NEW_REPORT_DIR
```

The hybrid command compares two complete encoder outputs while keeping
operations outside LayerNorm on CPU. Whole-model NPU execution requires
a separate gate.

The related regression suite passed 74 tests on SDK 2026.4.0, including
the existing graph, layout, mask, embedding and execution-plan cases.

## Follow-up on shared attention and projection boundaries

The compiler now proves full, causal and symmetric local padding masks
from their coordinate graph. The FXB uses the actual int32 input to
produce FP32 zero or negative-infinity bias on RNGD. It checks every
guarded coordinate, rejects reordered positions and keeps boolean
values with consumers outside the covered region. All-masked rows
retain PyTorch's safe-softmax behavior.
[PyTorch SDPA semantics](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention).

| Scoped FXB | RNGD and numerical result |
| --- | --- |
| 40-token Julia geometry, full mask | 3 cases exact, 1/1 Task-correlated step per call |
| 48-token Laya geometry, local window 128 | 3 cases exact, 1/1 step per call |
| 72-token active local mask, radius 64 | 3 cases exact, 1/1 step per call, build 7.04 s |
| 8 tokens, 2 heads, FP32 padding and attention | 12/12 steps on all 3 replay cases, maximum error 3.84e-7, all-masked output exactly zero |
| 40 tokens, 6 heads, FP32 padding and attention | 17/17 steps on all 3 calls, maximum error 6.56e-7, build 56.03 s, profiled calls 4.37–4.86 ms |
| 48 tokens, 16 heads, FP32 padding and attention | 17/17 steps on all 3 replay calls, maximum error 9.54e-7, build 49.06 s, profiled replay calls 4.16–5.96 ms |
| 40-token Julia RoPE with the actual frozen frequency | 6/6 compute steps on both calls, maximum error 2.39e-7, changed same-shape buffer rejected at reload |

No CPU fallback route was seen in these scoped runs. The 8-token
control and 48-token attention initially missed profiler events. Their
retained packages returned full evidence on replay. The SDK's fused
FP32 contraction failed during compilation at the 40- and 48-token
attention geometries with `Fail to cover valid range`. The materialized
alternative was still lowering when each 570 s trial stopped. The
selected route pads the short irregular contraction axes to powers of
two on device and crops scores before adding the mask. It crops the
second contraction after computing the weighted values. Both
all-masked outputs were exactly zero.

The RoPE proof now accepts direct frozen FP32 frequency buffers
without requiring a no-op cast in the graph. Every such buffer retains
an enforced hash in FXB. Consumers without that capability leave
the operations unadmitted. On a compatible consumer the mask and RoPE
changes reduced Julia from 359 to 115 unresolved nodes, Laya from
462 to 158, and JEV from 763 to 761 in this follow-up.

Bounded FP32 Linear uses the existing packed weight transpose,
FP32 contraction and bias-add rules. The actual Julia head fixture
used an 8 × 384 activation and a 128 × 384 slice of the real weight
plus bias. The native Linear export confirmed 3/3 NPU steps on each
of two calls, with maximum absolute error 8.35e-7 and no CPU routes.
Metadata admission reduced Julia further to 39 nodes, Laya to 154,
and JEV to 360. Larger FP32 Linear shapes still reach the existing
working-set limit. JEV's first remaining rule is the gated-delta QKV
transpose. Its failure groups also include slices, reshapes, repeated
heads, large FP32 contractions and cumulative sums. These are
metadata counts. Full-model FXBs remain unverified.

SAM 3.1's QKV projection still needs a strict device affine rule.
The official eager `addmm` ran with fallback disabled but differed
in 8,339 BF16-rounded values. The official AOT compiler with
`implicit_type_casting=False` rejected the FP32 `aten::addmm` import.
The existing split candidate is closer and retains the earlier five
BF16 differences. CPU experiments showed that even FP64 accumulation
changes the native CPU rounding in this fixture.

The independent BF16 GELU now has a public TCL lookup candidate.
The fixed lookup table is prepared once from the PyTorch reference
and uploaded before execution. Runtime values remain on RNGD.
The candidate matched 37,888 real SAM MLP activation inputs and all
65,280 finite BF16 bit patterns exactly, with two Tasks per call and
zero CPU routes. The profiled activation-only call took 0.86 ms on
the SAM fixture. This qualification applies to GELU. The MLP's affine
stage and the whole SAM encoder still require device acceptance.

The follow-up mask and projection probes are
`tests/hardware/probe_padding_attention.py` and
`tests/hardware/probe_projection_precision.py`. Raw reports remain in
`/root/.cache/julia-embedding-iuKLvF`,
`/root/.cache/sam31-layout-norm-zEEZZ4`,
`/root/.cache/laya-boundary-fCEEMy` and
`/root/.cache/jev-latest-preflight-x9lIlB`.

The final focused suite passed 103 tests on PyTorch 2.10.0 and
Furiosa SDK 2026.4.0.

## Common-rule follow-up and model-specific checks

An oversized dense FP32 Linear now uses the existing packed layouts,
FP32 contraction, concat and bias add. The planner splits output
channels, keeps each dot product's K extent intact, and applies the
existing short-axis alignment to the activation once. It crops rows
before the original bias add. A projection already inside the budget
still uses one contraction. The tile planner enforces the source layout
and per-contraction memory bounds as well as the final concat bound.

| Actual checkpoint projection | Build | Device checks |
| --- | ---: | --- |
| Julia MLP `[1,40,384] → [1,40,2304]` | 43.75 s | 40/40 NPU steps on both inputs, max error 6.68e-6, 11.2–12.8 ms profiled |
| Laya QKV `[1,48,1024] → [1,48,3072]` | 24.36 s | 52/52 steps on both inputs, max error 3.82e-6, 13.1–13.8 ms profiled |

Every output stayed inside the existing tolerance, with no CPU route.
The rank-two inverted key-padding bias uses the same integer mask EDF
family. FP32 attention accepts an explicit additive bias and can recover
the keep predicate when a proved zero/negative-infinity bias is compared
with zero. The two head probes cover three padding conditions each,
including fully padded rows. Question-type indices use the existing
checked int32 adapter and FP32 embedding. The real 3-row tables from
both models passed two exact NPU lookups and rejected an out-of-range
index. The full CPU outputs were unchanged with this input preparation.
The attention rewrite also admits equivalent strides on singleton axes
inside the region. With checked int32 index inputs, model-wide preflight
fell from 39 to 4 unresolved nodes for Julia and from 154 to 17 for Laya.
Their remaining common boundary is the marker gather and boolean score
mask. Laya also reaches its confidence feature calculations.
The next minimal case can compare the expanded gather indices with a
checked row gather, keeping the original invalid-index behavior and
testing both true and false score-mask positions.
The singleton-stride head probes recorded 16/16 Julia and 15/15 Laya
NPU steps on each of three padding cases. Maximum errors were 6.56e-7
and 9.54e-7 respectively. Both all-masked outputs were zero and neither
probe recorded CPU fallback. This attention-only fixture supplies
already packed K/V and exercises the original singleton-stride Q path.
The first fixture also included K/V packing and stopped in preflight on
an unresolved transpose before NPU execution.

JEV's QKV transpose and split now reach the existing packing frontier.
Static head repetition materializes complete rows with a gather where
the row contract allows it. The direct broadcast candidate reached the
240 s compiler limit. The gather route passed two tests on the actual
BF16 `[1,8192,34]` convolution result. Each of the three Q/K/V tensors
matched bit for bit with 4/4 NPU steps per call and no CPU routes.
Full-model preflight dropped from 360 to 96 gaps. The first is FP32
`cumsum`, followed by `exp` and oversized batched contractions.

SAM's actual FP32 QKV `[8,1024] × [1024,3072]` matched native CPU
bits by accumulating 192-term K panels in order and applying bias
after the first panel. The existing compensated FP32 FMA EDF and
the public cast EDF matched all 24,576 FP32 and BF16 values on RNGD.
All 256 FMA sites and the BF16 cast had official Tasks. The trace
also recorded the packing and panel-add tasks, with no CPU routes.
The profiled call took 4.61 s. This measured CPU accumulation order
is available as an explicit research route. The automatic fast
projection rule keeps its existing selection. The BF16 MLP uses a
different affine accumulation order. The best tested CPU candidate
still differed in 3 affine and 3 GELU values, with maximum affine
error 6.11e-5. Its strict gate remains open.

Reproduce the tiled Linear with
`tests/hardware/probe_large_fp32_linear.py` and the SAM affine with
`tests/hardware/probe_ordered_affine.py --panel 192`. The new logs,
retained FXBs and raw traces are under
`/root/.cache/linear-tiles-followup` on servers 5 and 25. The focused
SDK suite passed 119 tests. Whole-model FXB qualification remains open.

## Confidence, exact cumulative sum, and resident LayerNorm plans

The confidence matcher recognizes the closed FP32 last-axis softmax,
top-two gap, normalized entropy, and valid-count formula. It keeps any
index or tensor with an outside consumer. The explicit
`confidence_features=True` export option requires finite softmax values.
On the real Laya 42-token graph the matcher selected one region. The
one-choice and three-choice scoped FXBs built in 3.91 s and 4.70 s.
The SDK's reported confidence calibration is separate from these four
features. On the original 42-token fixture, all integer inputs fit
int32 and both CPU outputs stayed bit-identical after conversion.
Full 42-token preflight reported
7,126 regions and 244 unique kernel requests with zero rule gaps.
This receipt records metadata admission only.
The actual confidence-to-action-head fixture also matched the CPU
action output bit for bit and admitted all ten regions. In a separate
100 s compile probe, the first Linear's FP32 weight transpose
`[256,1028] → [1028,256]` and contraction `[1,1028] × [1028,256]`
were still in the compiler when the limit expired.

The [32-row exact scan probe](../tests/hardware/probe_prefix_scan_parallel_rows.py)
preserves the original serial FP64 addition order within each row.
The independent rows now share each dispatch. Increasing the maximum
tactics per stage from 32 to 64 reduced the two-plan, 1,799-step baseline
to 514 steps. On server 5, all four checks had 514 Task-correlated NPU
steps and zero CPU routes. The actual checkpoint capture, reordered
heads, cancellation/overflow, and special/subnormal cases matched the
FP32 prefixes and five-word final carry. The index was 64 in all cases.
Profiled call time fell from 416.9–430.4 ms to 121.3–143.8 ms. This is
an isolated FP32 `[1,32,1,64]` scan with Torch 2.10 CPU as the oracle.
The 128-tactic candidate passed the same four server 5 NPU cases with
322 correlated steps per call, zero CPU routes, and exact prefixes,
carry and index. Profiled calls took 79.6–82.6 ms, including transfers.
The exact scan remains outside automatic model selection.

The opt-in `ordered_layer_norm=True, preserve_layer_norm=True` options
bind finite FP32 ordered LayerNorm to the same resident execution-plan
format as the rest of the graph. Native `y`, `mean` and `rstd` have
individual bindings. Identical input-free constants are shared across
regions. The scoped residual-add, LayerNorm, and BF16 cast graph was
captured and packaged with 317 steps and 110 unique EDFs. The isolated
full-shape `[1,72,72,1024]` LayerNorm packaged with 315 steps and 108
unique EDFs in 110.97 s. These compile receipts require separate device
replay before performance or numerical acceptance.

SAM 3.1 full-encoder preflight admitted all 65 LayerNorm regions and
reported 293 unresolved nodes in other regions. Its first remaining
gap is the FP32 QKV projection, whose full shape exceeds the currently
qualified route. A 65-layer normalization-only composition passed FXB
plan validation at 3,380,453 JSON bytes (18,299 steps). This leaves
approximately 0.78 MiB under the 4 MiB plan cap for other regions.

Server 5 retains follow-up artifacts and replay scripts in
`/root/.cache/five-models-20261113/fix-c1` and
`/tmp/ordered-ln-plan-ccX91w`. The pending replay moved to server 3
under `/root/.cache/decision-fxbx/npu-followup-20261113`. Its SDK
overlay uses Torch 2.10.0+cpu, Furiosa Torch 2026.4.0 and TCC 2026.4.1.
The two confidence FXBs and the 32-row composed LayerNorm FXB built
and passed package checks on this stack. The replay waits for the
active process to exit using the OS process event, then rechecks
exclusive NPU ownership. Each probe records its own log and exit code.
The latest Wan UMT5 build observation on server 25 showed the compiler
still running at roughly one hour. Subsequent SSH attempts timed out
before authentication, so the exit status and runnable remain unverified.

### Server 5 replay

The one- and three-choice confidence FXBs passed 11 cases with 2/2
correlated device steps each. The 10-step confidence-to-action FXB
compiled in 67.76 s and passed six cases using the real frozen head,
including one original request and five altered logits/masks. Maximum
absolute error was 1.20e-7 for the confidence features and 0.001954
for action logits. The action choice matched the CPU result in all
six cases. All ten steps had NPU Tasks and no CPU route events.

The full Laya decision model at 42 tokens also passed independent
fxbX replay. Capture, planning, compile and packaging took 836.25 s,
including 829.79 s of compile, with 244 unique EDFs. Each of five calls
had 7,126 correlated NPU steps, no CPU routes and no compiler calls.
Both the decision and action logits passed `atol=0.02, rtol=0.02`.
Profiled execution-plan spans took 0.875–0.997 s per call. The FXB is
15,400,425 bytes and uses the separately retained weights. The current
receipt covers the fixed 42-token, three-choice input profile.
Reproduce with Laya 0.4.31, the pinned checkpoint and
`python tests/hardware/probe_laya_checkpoint.py SNAPSHOT NEW.fxb`.

On server 5 the Wan UMT5 encoder's first block preserved CPU output
through capture. Strict SDK import rejected its first BF16 query
Linear at `[1,32,4096]` with a `[4096,4096]` weight. The isolated
full-width TCL projection was still compiling at the 300 s limit.
A 512-output-channel FXB built in 169.54 s and passed both inputs with
one correlated NPU step per call, zero CPU routes, and a maximum
absolute error of 1.53e-5. Reusing the same EDF for all eight weight
tiles covered the complete query projection on two inputs. Each had
8/8 correlated tile calls, zero CPU routes, and max absolute error
0.000977. The sum of profiled tile-call wall times was 2.08–2.29 ms,
with activation and weights resident. These observations refer to
the server 5 reproduction. An independent FXB with the eight tiles
and device concat then passed all five calls with 9/9 correlated
NPU steps, no CPU routes, and no compiler calls.

For the initial resident LayerNorm, variance, epsilon addition and the
corrected square root matched CPU. The explicit TCL reciprocal differed
for 301/5,184 rows of the first fixture, with max error 1.91e-6.
Replacing the literal numerator with an FP32 ones tensor produced the
same error. Eager Torch device division on those inputs matched CPU.
The resident plan now refines the reciprocal using compensated FMA
for both the residual and the final correction. No host transfer is
needed between the graph stages.

The corrected 32-row residual/LayerNorm/cast FXB passed both inputs
bit for bit with 286/286 correlated compute steps per call. The
full-shape LayerNorm FXB matched all three outputs bit for bit on
all 65 original-frame LayerNorm captures plus the last-layer capture
from the flipped frame. All 66 calls had 284/284 correlated NPU steps,
zero CPU route events, and zero host transfers inside the trace.
Median profiled device-resident wall time was 35.73 ms, including
dispatch and synchronization. These traces cover LayerNorm, and the
earlier full-encoder preflight still has separate QKV and other gaps.
The corrected 65-layer normalization-only plan passed static
validation at 18,494 steps and 3,417,051 JSON bytes.
The next FP32 QKV was checked on 64 actual rows, sampling the beginning
and end of the 5,184-row input. The 192-wide panel recipe matched all
196,608 FP32 values and their BF16 casts bit for bit. Its 256 FMA sites
and final cast had correlated Tasks, with zero CPU routes. This probe
compiled in 15.94 s and took 21.26 s to run under profiling. The
panel recipe remains a scoped reference for the full-size projection.
The warm LayerNorm-to-QKV chain kept the tested rows resident and
matched the CPU QKV bits with 284 normalization Tasks, all 256
affine FMA sites, zero CPU routes and zero host transfers. The cold
chain included 14 SDK `compile_and_load` H2D events for eager layout
operations. The warm chain is a feature test with an eager affine
tail, so it does not establish compiler-free full-encoder FXB replay.

A naive repetition of the 322-step scan for 24 calls exceeded the
consumer's 4 MiB plan limit from the step and tensor records alone
(4,220,919 bytes with short identifiers, before other model regions).
The model-level integration needs reusable region calls or a more
compact scan lowering.

The server 5 receipts are in `fix-c1/laya-action-retry/summary.json`,
`fix-c1/jev-prefix-32row-128t/run-summary.json` and
`fix-c1/sam-rstd-checkpoint/summary.json` under
`/root/.cache/five-models-20261113`.

Use the existing exclusive NPU lease when running these probes. Each
`prepare` or `--prepare-only` phase builds without acquiring the NPU.

```bash
python tests/hardware/probe_confidence_features.py NEW_DIR --choices 3 --prepare-only
python tests/hardware/probe_confidence_features.py NEW_DIR --choices 3 --fixture LOGITS_PT --reuse
python tests/hardware/probe_ordered_layer_norm_plan.py prepare-exported NEW_NORM_DIR NORM_PT --rows 32
python tests/hardware/probe_ordered_layer_norm_plan.py run NEW_NORM_DIR NORM_PT --rows 32
python -m tests.hardware.probe_prefix_scan_parallel_rows --phase prepare --out NEW_SCAN_DIR --max-tactics 64
python -m tests.hardware.probe_prefix_scan_parallel_rows --phase run --out NEW_SCAN_DIR --fixture SCAN_PT
```
