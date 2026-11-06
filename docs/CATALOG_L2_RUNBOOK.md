# Catalog-driven L2 collection

This is collection-only research, not predictor training, model-weight training,
automatic promotion or model publication. The supplied `research_pack/20261107`
Catalog tool and eight input files are preserved unchanged. Use its `summary`,
`card`, `seed-config` and Python `iter_seeds()` API; do not dump its JSON files.

## Implemented scope and evidence

Two typed, stateless whole-layer rules are implemented once and reused without
LLM calls per configuration:

- R04: `down(SiLU(gate(x)) * up(x))`, baseline, packed gate/up, split down,
  and a three-program partition. F04/G01 inform the semantic strategy; this is
  our public PyTorch implementation, not a port of native Rust/NKI/Pallas ABI.
- R22: eval Conv → BatchNorm → ReLU, baseline, public PyTorch BN folding, and
  a two-program partition. Running statistics, epsilon, bias and original tensor
  immutability are checked. Training BN, residuals/state and other activations
  require another typed rule and are rejected.

Packing/folding, compilation, loading, H2D, correctness checks, profiling and D2H
are outside the measurement window and have separate preparation metrics.
Timing is the actual whole L2 resident-input → completed resident-output path,
including necessary dispatch/completion and program boundaries. It is never a
sum of independently measured L1 latencies. Inputs/weights are initialized from
pinned model configurations: this is component performance research, not a
pretrained model quality claim. Row boundary probes are explicitly labeled.

The independent CPU oracle uses FP64 accumulation with explicit BF16/FP32
intermediate rounding. Fixed tolerances are not relaxed on failure. Partitioned
paths additionally compare intermediate gate/up/product or convolution values.
Real execution requires fusion8/Single, disabled CPU fallback, official SDK task
trace, completion, numerical pass and no compilation during measurement.
Task UIDs are local to a Runnable in SDK 2026.4: each partition has its own public
Profiler and retained raw trace; global UID counting would falsely reject them.
Timing calls have no profiler and only the final completion synchronization.

The catalog's 23 candidates, 26 scenarios, 37 sources and 65 native contraction/
row-tile seed configurations are research, not verified execution support.
Those 65 remain pending until a native generation/ABI adapter is validated.
No native failure label or latency is fabricated. Upstream published timings
are never local Y or ranking labels. SQLite separates research/seeds, registered
rules, local results and repair lineage. A failed or unstable record has NULL Y.
Source/config revisions, source hashes, contracts, exact bindings, executable
DAG wiring, environment, split groups and proof files are retained.

## Remote campaign

Work folder: `/root/TPLMachine`. New private data is separate from old evidence:

```
/root/TPLMachine/data/campaigns/catalog-l2-20261107 ->
/root/.cache/tplmachine-collections/catalog-l2-20261107
```

Old collection/data is unchanged. Global admission includes both the collection
root and `/root/TPLMachine/data`, deduplicating hard links. Stop before 100 decimal
GB with 2 GiB admission margin; also enforce effective cgroup memory and free
space. Owned configuration-only HF downloads are copied with revision/hash,
then removed using installed `hf cache` commands. Shared HF caches/tokens are
not cleared. Native crash/timeout receipts remain and subsequent candidates can
proceed; repeated device faults trigger the existing health circuit breaker.

CPU preparation uses isolated compiler processes, up to 90% of effective CPU
allocation, bounded further by memory. On the observed 16-core allocation this
means 14 cores rather than 90% of the physical 128-core host. Compilation queues
are bounded by job count and bytes. CPU compile windows drain before exclusive
NPU timing, intentionally avoiding polluted performance labels.

2026-11-07 control paths:

- frozen source: `/root/TPLMachine/source_snapshots/catalog-l2-v3`
- small gate: `.../catalog-l2-20261107/jobs/canary-v3`
- detached main supervisor: `.../catalog-l2-20261107/jobs/collection-v3`
- new measurements: `.../catalog-l2-20261107/main-v3`
- shared stop: `.../catalog-l2-20261107/STOP.json`

The detached handoff waits for a kernel process-completion event, checks that
both layer families have accepted NPU measurements, then executes the collector.
A failed gate cannot start the main run. SIGHUP/SSH disconnection does not end
the supervisor or its child. The previously requested 10:00 KST Nov 7 cutoff is
retained; an exhausted finite queue may finish sooner. No redundant infinite
reruns are performed just to keep hardware busy. No Codex polling is needed.

From SSH, request graceful stop (machine checks at most every 300 seconds;
native child watchdog can terminate an unresponsive process):

```bash
cd /root/TPLMachine/source_snapshots/catalog-l2-v3
/root/.cache/tpl-campaign-host-env/bin/python -m tplmachine.research.l2_collect stop \
  /root/.cache/tplmachine-collections/catalog-l2-20261107
```

Read `main-v3/progress.json`, `result.json`, `summary.json`, `failures.jsonl`,
`catalog_results.sqlite`, and job `result.json` only when needed. For one
completion event use `python -m tplmachine.research.jobs wait JOB_DIRECTORY`.
Resume with the same frozen source, root, environment, pinned pack and original
deadline: accepted artifacts are reused and failed candidates retained. A source
or policy change needs a new campaign/version, never overwrite old measurements.

## Local verification

```bash
python -m unittest discover -s tests
python research_pack/20261107/tpl_catalog.py summary
```

Canary v1 exposed and retained a new loader path bug (no NPU Y).
Canary v2 passed 6 candidates, 44,880 timed calls, two independent contracts;
three partition candidates were rejected by the old globally-unique UID
assumption, with no `run_by_cpu` model route. V3 fixes this by per-program traces.
Final V3 receipts are authoritative; do not infer its success from CPU tests.

V3 actual RNGD canary: **9/9 candidates accepted, zero failures**, two contracts,
57,390 main timed calls; each program has NPU trace evidence and fixed numerical
checks. The event-gated main supervisor PID is 4022969. Its authorized handoff
receipt was written at 2026-11-07 06:22:28 KST; it then starts configuration
bootstrap and the 36-query/144-plan bounded main worklist. This is a start receipt,
not a claim that the full collection has already finished.

The exact non-secret launch environment is saved server-side as
`/root/.cache/tplmachine-collections/catalog-l2-20261107/campaign.env` (mode 0600).
Source this before a manual resume to preserve global storage accounting, the
compiler cache and shared stop path. Do not remove a stop request to resume
without deciding explicitly that collection should continue.

```bash
source /root/.cache/tplmachine-collections/catalog-l2-20261107/campaign.env
cd /root/TPLMachine/source_snapshots/catalog-l2-v3
python -m tplmachine.research.l2_collect run \
  /root/.cache/tplmachine-collections/catalog-l2-20261107/main-v3 \
  --pack "$PWD/research_pack/20261107" --deadline 1794013200
```

Run only when the existing detached collector has exited. The campaign lock
rejects a duplicate coordinator; changing the cutoff requires a new version.

The main run has now finished normally. See the [final result report](CATALOG_L2_RESULT_2026_11_07.md):
144 plans processed, 56 approved, 88 rejected; raw evidence is retained. The
finite queue exhausted at 07:04:53 KST, before the 10:00 cutoff. This supersedes
the earlier start-only status above; no automatic repeat was started.

Failure investigation and versioned repairs are documented separately in
[the repair report](CATALOG_L2_FAILURE_REPAIR.md). The initial result remains an
immutable baseline; a later repair run does not rewrite its 56/88 accounting.
