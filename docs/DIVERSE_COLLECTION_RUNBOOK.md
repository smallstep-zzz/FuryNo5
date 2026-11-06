# Diverse collection — Nov 6/7, 2026

This is a new user-authorized **collection-only** campaign. Prior stop notes and
old measurements/checkpoints remain intact. No weight training/fine-tuning,
predictor fitting, automatic promotion or HF/PyPI publication is performed.

## Limits and locations

- End: **2026-11-07 10:00 Asia/Seoul** (01:00 UTC), at most 12 hours per run.
- Shared private-data admission: **100,000,000,000 bytes**, including legacy data,
  current HF download/Xet caches, artifacts and fixtures; 2 GiB in-flight reserve.
- The project filesystem had only about 5 GiB free. Actual new data therefore lives
  on the remote NVMe at `/root/.cache/tplmachine-collections/diverse-20261106`.
  `/root/TPLMachine/data/campaigns/diverse-20261106` is its discoverability symlink.
  Storage accounting walks both the real NVMe root and old project data, skips
  symlinks and counts each inode once. The source snapshot records actual paths.
- CPU: 90% of current effective affinity, with cgroup memory admission; do not assume
  the host's 128 cores are available. CPU compilation drains before NPU latency
  windows. Existing FXBEX device lease and allowlist are used, without reset/reboot.
- Up to 5,000 primary successful measurements; six plans per contract where legal;
  prepared queue four / 512 MiB. Models receive a fair share of remaining wall time,
  capped at 30 minutes of primary measurement each. Unfinished candidates remain
  partial and are not described as fully collected.

## What changed

Candidate selection is baseline + transform-family strata with seeded uniform
sampling inside strata, rather than favoring large source-op/materialization cost.
All proposed/selected/excluded plans are recorded. Full CPU forwards precede final
fixture selection: reservoir strata include family, size, module position, phase
and dtype. Both FP32 and BF16 contracts are captured. Source alias relations are
recorded; detached fixture inputs intentionally do not preserve source aliasing.

The frozen manifest plans 14 train/dev models across encoder, decoder,
encoder-decoder, CNN, vision transformer, generation and audio families, plus three
final-test models whose performance labels are **not opened**. Google MobileNet is
explicitly blocked at metadata admission (`license=other`); it is not silently
counted as a successful model or replaced. Missing coverage is a reported result.
Backbone relations, pinned revision, license, size and actual loader class remain
provenance, never model-name features.

Selected tensors are content-addressed outside the model cache, with hashes, exact
values, shape/dtype/stride, input and CPU oracle. Standalone graph candidates retain
original export, compiler input graph, edges, transform plan and executable.
Small real Sequential/MLP graphs are separately archived where public export works;
these are marked `measurement_missing` until a matching translator is registered.
Public Conv1d templates have CPU tests; actual SDK/NPU success must still be proven.
Unsupported norms, embeddings, activations, oversized operands and cache/state
transitions receive SupportGap records. Pure module observations inside prefill or
decode are **not** whole stateful decoder support.

## Timing protocol

`resident-single-request-mean-v3-b30` uses 10–50 warmups, five pilot calls, then
30 blocks (extend by ten to at most 60). Each block repeats
`clamp(ceil(20 ms / pilot median), 1, 1024)` completed executions. The primary
label is **sum(elapsed) / sum(executions)**, retaining all valid slow samples.
Arithmetic mean, median, SD, MAD, CV, block quantiles, drift/error heuristics, actual
counts and timestamps are retained. Quantiles describe block means, not per-call
p95. This is host dispatch + public completion latency with resident tensors,
not pure device-kernel time. Compile/load/H2D/D2H/profiling/warmup/serialization are
outside the timed interval. Candidate timed budget starts at 120 seconds;
incomplete or unstable records remain separate from normal regression labels.

Within a canonical contract, paired comparisons additionally require **identical
input/constant bindings**; do not compare plan A from one model's weights with plan
B from different weights. For at most two <=5% near-tie groups per model, budget
permits sessions 2 and 3 in fresh processes, using exactly the same executable and
bindings. Session repeats do not add independent contracts or candidates. Deferred
checks and session IDs are recorded. No heuristic is claimed as guaranteed 95%
coverage or statistical significance.

## Safe model rotation

`model_cache/OWNER.json` binds the canonical campaign path. `HF_HUB_CACHE` and
`HF_XET_CACHE` are set before child imports; source loader calls use explicit cache
paths. The lifecycle lock spans extraction, NPU work and cleanup; extraction
readers inherit its FD. Each model is completed/partial/failed explicitly, workers
exit, then **only this owned cache** is enumerated with installed `hf cache ls` and
removed with explicit `hf cache rm --cache-dir ... --yes TARGET...` IDs. No assumed
`--all`, no shared HF_HOME/token removal. Untracked/incomplete model leftovers stop
new downloads; Xet cleanup is restricted to the owned inactive Xet directory.
After removal, all selected CAS fixtures are reopened and checked independently.

## Stop, status, resume

The daemon checks `STOP.json` every 300 seconds at machine level (no LLM calls).
Long child waits also check it at 300-second kernel-wait boundaries. A stop may take
additional bounded process cleanup. Chat is not read by the server: the agent
writes the file when a stop message arrives, or use the CLI yourself:

```bash
cd /root/TPLMachine/data/campaigns/diverse-20261106/source-v5
/root/.cache/tpl-campaign-host-env/bin/python -m tplmachine.research.diverse_collection \
  stop /root/TPLMachine/data/campaigns/diverse-20261106
```

Use the same module's `status ROOT` for compact campaign state and
`python -m tplmachine.research.jobs status ROOT/jobs/collection-v5` for its durable
supervisor receipt. `jobs wait` blocks on a kernel completion event, not repeated
LLM status polling. SSH disconnection does not own the detached job lifetime.

Resume only with the original frozen manifest/source version and unmodified raw
fixtures. Clear STOP explicitly, preserve/extend the authorized deadline as a new
control record, and launch `run ROOT --deadline UNIX` through `research.jobs start`.
A campaign lock refuses concurrent coordinators. Existing accepted exact-scope
measurements and exact failures are reused; immutable exports are not regenerated.
A source/numerical protocol change requires a new version, not relabelled evidence.

## Outputs and acceptance

`collection_manifest.json`, `measurement_policy.json`, source manifests, CAS tensors,
original/transformed graphs, executables, raw official traces and block records;
`failure_index.jsonl`, `duplicate_index.jsonl`, `dataset_index.json`, coverage/timing
JSON+Markdown reports, cache-cleanup and session ledgers, resource accounting and
SupportGap reproducers are retained privately. Report independent contracts,
different executable/binding candidates and total repeat calls separately.

Safety evidence before broad collection: six-family protocol canary accepted four
measurements (28,200 main calls, 30 blocks each). Owned-cache cleanup and CAS smoke
then accepted three candidate measurements at 30 blocks each; three unsupported
candidates were retained as failures. Weighted means matched raw block totals.
Stop-signal testing confirmed child cancellation and reaping. This is collection
validation, not model speedup or whole-model support. Final quality reports must
state actual coverage and missing structures instead of treating budget targets as
successful quotas. No training is triggered after collection ends.

References: [HF CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and
[PyTorch benchmark utilities](https://docs.pytorch.org/docs/stable/benchmark_utils.html).
The 10/30/60 policy numbers are our operational policy, not official standards.
