# Catalog L2 collection — 2026-11-07 final report

**The implemented finite queue finished normally: 144 candidate plans processed,
56 accepted hardware observations, 88 rejected attempts.** This completes this
collection run, not all research-catalog implementations or whole-model porting.

## Verified results

| Item | Result |
|---|---:|
| Detached supervisor | completed, exit 0; queue exhausted |
| Supervisor start / finish (KST) | 06:21:30 / 07:04:53, November 7 |
| Wall time, including canary gate wait | 2,603.16 seconds (43m 23s) |
| Main workload | 36 contracts, 144 candidate plans |
| Contracts with at least one approved result | 18 |
| Approved candidate observations | 56 (38.9%) |
| Rejected attempts | 88 (61.1%) |
| Approved main timed calls | 291,960 |
| Global retained storage after run | 11,002,031,882 bytes (~11.00 GB); cap 100 GB |
| Predictor/model-weight training | none |

The separate V3 small canary passed 9/9 candidates and 57,390 timed calls.
Those canary calls are **not** included in the main-run count above. The main
supervisor started before the canary finished and waited for its completion event.
It then authorized the main collector. No SSH connection was required afterward.

Approval requires the fixed numerical contract, public SDK NPU task traces,
completion, no observed CPU model route, and no compilation during timing.
Warmup, loading, preparation, H2D/D2H and profiling are excluded from measured
resident whole-layer execution. Timing uses repeated equal-count blocks; it is
not the sum of separate primitive benchmarks. The input/output boundary still
includes host dispatch and completion overhead. Results do not establish a
whole-model speedup or final-model accuracy.

## What Hugging Face was used for

Pinned configuration files were downloaded from:

- `HuggingFaceTB/SmolLM2-135M`
- `Qwen/Qwen2.5-0.5B`
- `microsoft/resnet-18`

No pretrained weights or full models were downloaded/executed in this campaign.
The configurations provided dimensions for initialized-weight, stateless R04
Gated MLP and R22 eval Conv → BN → ReLU component experiments. Configuration
copies, revision/hash provenance and independent numerical references were
retained. Owned download caches were cleaned using the installed HF CLI workflow;
shared caches and tokens were not reset.

## Rejected-attempt breakdown

| Observed gate / error | Count | What is established |
|---|---:|---|
| Final NPU numerical oracle failed | 42 | Final output failed the fixed tolerance |
| L2 intermediate numerical check failed | 23 | At least one inspected intermediate failed the fixed tolerance |
| Other preparation/CPU-oracle failure | 11 | Preparation failed; individual root causes still require classification |
| Compiler `owner mismatch` | 5 | Compiler diagnostics explicitly reported inconsistent ownership state |
| NPU coverage missing or CPU model route observed | 5 | Combined audit gate failed; CPU fallback is **not established** by this message |
| Fixture tensor integrity failure | 2 | Input-integrity validation rejected the binding |
| **Total** | **88** | No latency training label admitted for these attempts |

The earlier short description “failed/unstable” follows the collector's generic
summary field. In this run, all 88 retained failure rows have preparation or
load/accuracy/trace failure stages; this report does not claim 88 unstable timing
measurements or 88 unsupported NPU operators. Several rows may share one cause.
The supervisor's exit 0 means the queue was processed, not every candidate passed.

## Facts, hypotheses and follow-up

**Facts:** exact counts above are from the final result, supervisor receipt and
machine aggregation of all 88 failure rows. Original evidence remains unchanged.
No rejected candidate has an admitted local timing Y. The catalog's 65 native
seeds remain pending, and no native Rust/vISA ABI validation is claimed.

**Unverified hypotheses:** common precision/lowering behavior could explain
multiple numerical failures; the ownership failures could share a compiler
transformation issue. Integrity errors could arise in fixture creation, binding
or serialization. The counts alone do not identify the faulty component.

**Next work:** first isolate the two integrity failures so numerical diagnosis
uses proven bindings; group the 65 numerical failures by dtype/shape/plan and
find the earliest divergent intermediate with a small retained reproducer.
Separately inspect the five coverage failures' raw per-stage traces and CPU
route events. Reduce ownership diagnostics to the first common graph pattern,
and classify the other eleven preparation failures. Keep tolerances fixed and
use a new source/campaign version for fixes. Do not rerun the entire queue before
those minimal reproductions justify it. Existing results must remain immutable.

## Evidence and reproducibility

- Frozen executable source: `/root/TPLMachine/source_snapshots/catalog-l2-v3`
- Main private evidence: `/root/.cache/tplmachine-collections/catalog-l2-20261107/main-v3`
- Main completion receipt: sibling `jobs/collection-v3/result.json`
- Aggregate machine report: [CATALOG_L2_RESULT_2026_11_07.json](CATALOG_L2_RESULT_2026_11_07.json)
- Procedure, limits and stop/resume commands: [runbook](CATALOG_L2_RUNBOOK.md)

The JSON report contains aggregate metadata and one identifier per failure group,
not training tensors, model payloads or raw traces. Those remain remote and
excluded by `.gitignore`. This reporting task did not restart collection.
