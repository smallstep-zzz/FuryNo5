# Common-mechanism repair, 2026-11-10/11

**LFM2 metadata gaps217→0 and Qwen0.8B855→108; three small actual FXBs pass RNGD reloads. Whole-model acceptance remains untested; exp/softplus/cumsum and Whisper LayerNorm are the remaining qualification blockers.**

This extends [the earlier shared-family results](SHARED_FAMILY_PROGRESS_20261110.md).
No model-name production branches, checkpoint/config edits, SDK upgrades or CPU
model fallbacks were added. Tests use the installed Torch2.10/Furiosa2026.4,
fusion8/Single, fallback disabled. The requested final whole-model execution and
full regression were deliberately excluded. No new HF weights were downloaded.

## Diagnose once, repair a family

`operator_catalog` now retains the FX dependency graph as bounded metadata.
`research.repair_queue` separates the first blocked frontier, downstream local
contract failures and propagated missing bindings. It also groups typed variants
into candidate common mechanisms, with at most two representatives per family.
The CLI prints counts, not the entire graph. Existing v1 ledgers remain readable.

```sh
python -m tplmachine.research.repair_queue --campaign CAMPAIGN --out repair.json --limit 3
```

The legacy `root_cause_count` JSON key remains for compatibility, but it counts
triage groups. DAG reachability is potential influence, not a number of solved
nodes. Downstream local dtype/layout/numerical contracts still require validation.
Missing attributes/dependencies remain unknown. A family label is not permission
to reuse one compiled binary for different contracts.

The older `fxb-model-campaign/retest-01` report shares layout/tuple/static-value
symptoms with this cohort. Its ResNet/SegFormer spatial failures are distinct and
were deferred. Its node totals must not be compared with a different capture as
an improvement percentage.

## Reusable implementations

| Mechanism | Shared implementation and guards | Small NPU evidence |
|---|---|---|
| View/layout boundary | `layout_boundary_reason`, `layout_frontier_reason`, one reused packing clone per legal fanout frontier; incremental downstream metadata refresh; rollback if escaping output ABI changes | 27 compute graphs,216 Tasks,12 calls,bitwise,CPU0/unknown0 |
| Late tuple exposure | Normalize static split/getitem again after decomposition, using the existing layout path | Included in the layout evidence; not a separate duplicate success count |
| Causal plus padding mask | Prove integer mask and static coordinate condition as one semantic family; reuse existing cast parsing; no boolean tensor ABI | 3 cases,changed masks,fresh loads,bitwise,CPU0 |
| Constant padding | One rank1–5 BF16/FP32 prefix/channel/suffix concat generator; finite exactly representable literals; explicit layout packing and128MiB working limit | 3 cases,4 changed calls each,bitwise including nonfinite data |
| Numeric triangles and static masks | `matrix_condition`/`condition_template` shared by tril,triu,proven triangular masked_fill and eye; no dynamic mask assumption | F32 tril and masked_fill each1 compute graph; eye is static preparation |
| Static constructors | Metadata-only zeros/ones/full/new/like recognition, no runtime data reads; large full limited16MiB, arbitrary-value/iota preparation still64KiB | 2 large-full and2 FP32-iota cases; static preparation is not compute coverage |
| Redundant cast attributes and exact copy | Remove captured CPU device only when source/output/request agree; same-dtype copy uses `TensorOperation`, not floating arithmetic | 65,536 BF16 patterns and65,536 FP32 patterns,including NaN payloads/subnormals,bitwise |
| Cross-broadcast arithmetic | Public EDSL-compatible `EinsumByVe` when neither binary operand spans the output axes; preserve return-axis annotation | Tiny and actual32MiB FP32 product,3 changed calls each,bitwise |
| FP32 contraction | Separate public VE route, input/product/accumulation/output FP32; equal batch prefixes, rank2–5,dense; aligned geometry fused, irregular geometry materialized | Two tested strategies,5 changed calls each,CPU0; actual recurrence max error3.052e-5 at fixed atol/rtol3e-5 |
| Value alias | Reuse the existing tensor binding only after equal shape/dtype/stride/storage-offset proof | Focused CPU contract checks; contributes no kernel or compute count |
| Positive stepped slices | Shared `normalize_slice`/`SliceGeometry`; read via leading-axis packed gather and restore; write via bounded pure interleave-concat | Read3 cases×3 calls and write4 cases×4 calls,all bitwise,CPU0; selected NaN payloads/Inf/signed0/subnormals preserved |
| Repeated static positions | Exact raw-bit `axis_iota` recognition and inputless i32 arange→FP32 conversion→broadcast; runtime inputs never sampled/narrowed | Actual `[3,1,16,1]` starts0 and−2^24,2 fresh loads/6 calls each,exact;static preparation,compute0 |

The related CPU integration check ran120 tests:119 passed,1 overload-dependent
skip,0 failures. Compiler and NPU constructors were guarded off. Test receipts
retain actual producer/consumer paths and source hashes; an old installed fxbX
must not silently replace the matching source consumer.

The matched cached-fixture preflight then reached **LFM2 217→0** metadata gaps
and **Qwen3.5-0.8B 855→129**, without compilation or device allocation. These are
admission results, not whole-model NPU acceptance. The remaining129 initially
split into exp72,softplus18,cumsum18,16 stepped read/update symptoms and5 repeated
static-position symptoms. The last two mechanisms were investigated as shared
families instead of being mislabeled as the older rank5 compiler failure.
The final affected-Qwen-only metadata check removes all21 of those symptoms:
**108 gaps,3 operator/reason groups:exp72,softplus18,cumsum18**. No compilation
or NPU execution was performed by either model-level preflight; LFM2 was not
unnecessarily rerun after its0-gap result.

The stepped reader initially failed at compile time with `there is no axis
inside the row to pad`; none of those failures reached the NPU. Public gather
with the selected axis moved before a flattened non-singleton row solved the
actual rank3 cases. `Other=1` remains an explicit guard, not inferred support.
The writer caps its selected dimension at128 and uses only slices/concat/copy,
avoiding floating arithmetic on special values. Both paths share normalized
positive bounds and retain dense/no-alias/byte-budget guards.116 old unit-step
layout programs and21 old full/iota programs keep byte-identical DSL; unchanged
copy/select/unit-write source hashes are retained too. Cache identity includes
the shared geometry helper for both readers and writers.

FP32 contraction reuses the existing TCL compiler/cache/EDF exporter. Its two
current generated sources are byte-identical to the independently executed
receipts. The fused aligned example compiled in42.86s; the materialized tiny
example needed468.54s. Active compilation was allowed to continue. These are
preparation durations, not inference latency or proof of universal geometry.

## Numerical failures remain failures

- **Prefix sum:** the public FP32 prefix-reduce candidate compiles and has NPU
  Task evidence, but cancellation gives last value2 instead of CPU1 and992/1024
  mismatches. Future NaN/Inf masking tests pass. Different accumulation ordering
  or precision is a hypothesis; NPU execution alone does not qualify this rule.
  The reproducible research probe is retained, with no default registration.
- **Unbounded sin/cos:** primitive trigonometry produces nonfinite outputs outside
  its qualified range. A public FP32 range-reduction candidate passes32,768
  values across both operations,including periodic boundaries and abs(x)10000,
  max absolute error1.863e-7 at fixed3e-6 tolerances. General sin/cos stays
  quarantined; production use requires a finite compile-time/frozen-buffer proof.
- **exp:** strict CPU subnormal agreement still fails due observed FTZ behavior.
  The default rule remains disabled; no relaxed tolerance hides it.
- **softplus:** the installed public `tcl.operation` has no direct softplus or
  log1p operation. A new decomposition needs its own stable exponential/logarithm
  and subnormal tests. Sharing the exp arithmetic risk is a hypothesis, not proof
  that all18 softplus nodes have the same measured failure. No naive
  `log(1+exp(x))` rule is silently promoted.
- **Whisper:** the prior596-step replay is execution evidence, not original-model
  accuracy. Its shared LayerNorm/FMA rounding blocker remains as previously
  documented; another whole-model build was not launched.
- **Irregular BF16 triangle:** one optional CPU-active compiler was incorrectly
  interrupted after132s by an agent. This is recorded as agent-interrupted, not
  SDK failure. It was restarted durably without the short cutoff and compiled
  successfully in1169.06s;4 changed NPU calls,8 Tasks and bitwise comparison then
  passed with CPU routes0. Its retained history is separate from the F32 cases.

## Actual native FXB readback

The unchanged fxbX consumer `f4025ef` generated and reloaded three real native v2
files through these rules, rather than merely returning a compile object:

- **Common features:**580,765-byte FXB, external SafeTensorWeights, official
  show/inspect and public native metadata pass. Three fresh loaders/14 calls,
 196 Tasks,6 compute steps plus1 preparation;bit mismatches0,CPU routes0.
  A captured alias reuses the original output binding and creates no extra kernel.
- **Bounded trig:**230,771-byte FXB, execution plan v2 with one frozen-phase
  guard. Independent7-call replay plus2 fresh loads×4 calls passed;all5 compute
  graphs had correlated NPU evidence,unknown0,CPU0,max error2.385e-7. Changing a
  same-shape frozen phase is rejected before NPU construction/prediction/compile.

- **Final stepped features:**363,978-byte FXB, external frozen-bias weights,
  official show/inspect and native-v2 metadata pass. It combines step3 read,
  functional copy/scatter and exact axis-iota positions in one small graph.
  Independent6-call replay plus2 fresh loads×4 calls passed bitwise;readback
 112 Tasks,all6 compute steps traced,CPU0,1 preparation step counted separately.
  Verified build took24.85s. This is not a whole HF model or speedup claim.

Readback prohibits compiler calls and producer imports. Native FXB weights and
buffers remain external. Official inspection does not imply Furiosa-LLM model
registry or dynamic KV support. The small files and remote paths are recorded in
the JSON receipts; binaries and checkpoints are excluded from Git.

Both new diagnostic probes first assumed a successful export always kept
`preflight.json`. Their harness failures were retained and fixed without
recompiling the valid FXBs. The producer now mechanically writes its admission
receipt before every gaps-free compilation, and returns the path in the build
report. Two focused CPU boundary tests verify retention before compilation and
after a simulated compiler rejection. This reporting-only change does not alter
the executable or turn admission into an execution claim.

## Evidence and replay

[Evidence index](validation/common-mechanisms-20261110/evidence-index.json) links
small summaries and retained remote source/trace/EDF locations. Raw traces,
tensor fixtures and compile logs remain on the servers; weights and large logs
are not committed. Research probes live under `tests/hardware/` and do not change
normal operator admission simply by existing.

Use `python -m tplmachine.research.jobs start JOB -- COMMAND`, then the durable
`jobs wait JOB` completion event for long compilation. Read its completion status;
the wait process's exit status alone does not establish success. Never abort a
CPU-active compiler just because a few minutes elapsed. No continuous LLM polling
or paid SDK calls are required for generation, queueing, comparison or summaries.

## Applied source and remaining work

Server5 `/root/TCLMachine` now selects immutable source commit `82b5daf`;
`/root/fxbX` remains the matching `f4025ef` consumer. The previous source snapshot
is preserved. No global SDK/environment install was changed.

The next shared arithmetic tasks are strict exp subnormals, a qualified stable
softplus and prefix accumulation; Whisper also retains its original-reference
LayerNorm/FMA issue. They are not108 independent implementations. Whole LFM2/Qwen
compilation, inference/state/quality and final broad regression remain untested
under the user exclusion; metadata0 must not be presented as complete support.
