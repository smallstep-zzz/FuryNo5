# One-model improvement-mode validation

**Passed collection, provenance, reuse and real NPU checks. The new auxiliary
predictor did not generalize well enough and was not activated.**

Model: existing pinned `furiosa-ai/Qwen3-8B-FP8` assets. No downloads, HF cache
deletion, SDK upgrade, production model change or LLM/API call occurred.

| Check | Actual result |
|---|---|
| Config-derived symbolic mm workload requests |84 (7 projection roles×12 row buckets)|
| Unique official TCL evaluations |48, all successful|
| Estimator-collection elapsed |3.924s, excludes Python/SDK startup and TCL generation|
| Same-workspace second collection |48 reused,0 new tool calls,0 NPU calls;0.380s|
| Separate-process duplicate claim check |Two collectors requested the same4 new shapes; total4 evaluations, not8|
| Compiler-cost surrogate |Smoke fit/save/reload passed;48 rows,2 training and2 held-out shape groups|
| Surrogate validation mean absolute log error |1.698 versus constant baseline0.897; retained baseline|
| Model-derived NPU mm |BF16 `[1,4096] @ [4096,1024]`, initialized inputs; zero mismatches|
| NPU evidence for that mm |2 SDK task events,1 expected UID group,0 uncovered graphs,0 observed CPU routes|
| Standalone audit timing |30 unprofiled completed calls, resident mean77.96µs; compile8.02s, load/H2D0.061s excluded|
| Native official Qwen FXB |Three prompt calls returned; first text included `2 + 2 equals 4`|
| Official EDF Profiler |1752 valid device-cycle observations,0 invalid rows|
| Runtime-only API |Actual small accepted plan ran with numerical+trace acceptance; public compiler API and improvement workspace creation were guarded, neither called|
| Regression/concurrency checks |22 affected tests passed on SDK Python3.11; SQLite concurrent initialization stress passed20 runs|

The transformer configuration yields four independent `(K,N)` groups, not48
architectures. Held-out groups exposed poor surrogate extrapolation. This is a
useful negative result: keep the exact official estimator and collect more diverse
contracts before attempting a larger fit. The existing hardware ranker, runtime
decision and production model remain unchanged. No performance improvement of the
original Qwen model is claimed.

The NPU mm is one model-derived BF16 feature, not full-model conversion or a
numerical check of the original FP8 checkpoint. Native FXB profiling is a separate
four-PE execution path; its cycles are not calibrated against the eight-PE BF16
feature. Task labels combine different layer programs; exact EDF file identity
remains unknown. These1752 observations are not1752 independent model examples
and are not promoted into the unprofiled host-latency trainer.

The first whole demo returned an adapter error **after both NPU children succeeded**:
the installed EDF profiler emits headerless
`"ClusterId(npu2pe0-3)","Tokenwise ...",cycle` CSV, differing from the older
documented numeric-device/headered format. A strict adapter for the observed format
was added and the saved CSV was reprocessed with `--mode summarize`. No successful
NPU job was rerun to fix this parser. The original failure receipt and initial
runner remain under the durable server report directory.

The report contains one structural issue, `surrogate_shape_generalization_gap`,
owned by TCLMachine. No genuine kernel repair was required by this demo. Unit
fixtures separately checked that multiple numerical failures become one FHA-owned
packet and exact re-imports do not inflate counts. No paid repair agent was invoked.

Evidence:

- [Main summary](summary.json), [tool capabilities](capabilities.json),
  [reuse check](reuse.json), [runtime-only check](runtime.json).
- [Final grouped feedback](latest_feedback.json),
  [independent collector receipts](parallel.json). These include four extra
  concurrency-test shapes: the shared dataset then contains52 estimates and91
  logical requests, without changing the frozen48-row training proposal.
- Durable complete report/ML proposal:
  `/root/TPLMachine/reports/improvement-mode-20261108/`.
- Raw data/SQLite/TCL/profile copies:
  `/root/.cache/TCLMachine/improvement-v1/`.
- Runtime-only raw trace:
  `/root/TPLMachine/reports/improvement-runtime-20261108/`.
- Independent process-claim reports:
  `/root/TPLMachine/reports/improvement-mode-20261108-parallel-{A,B}/`.

Raw datasets, EDFs and trained `.ubj` files are intentionally not committed. The
typed generator, pinned model/config provenance and commands in
[IMPROVEMENT_MODES.md](../../IMPROVEMENT_MODES.md) retain the means to regenerate them.
