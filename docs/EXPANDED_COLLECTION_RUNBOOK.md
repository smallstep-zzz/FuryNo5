# Autonomous expanded HF collection — November 7, 2026

The user requested about five times the previous 13-model campaign: **65 new HF
repositories have passed live metadata admission and were frozen**. Existing
attempted/final-test repositories are excluded; checkpoint variants retain source
relations and an architecture diversity cap. This is real pretrained-weight CPU
feature extraction followed by NPU fragment validation, not config-only sampling,
whole-model support, model-weight training or predictor fitting/publication.

CPU-only reservoir/adapter, metadata safety, multi-process tensor publication and
functional-gate tests ran before handoff: 133 tests, two optional Rust skips.
Actual fixed-layer NPU checkpoint details are in the [repair report](CATALOG_L2_FAILURE_REPAIR.md).

## Queue and bounds

- Work: `/root/TPLMachine/source_snapshots/expanded-final`.
- Data: `/root/.cache/tplmachine-collections/expanded-20261107-v2`, also linked
  under `/root/TPLMachine/data/campaigns/expanded-20261107-v2`.
- Supervisor: `jobs/collection-final`, PID 354358 at launch.
- Disk/data watcher: `jobs/resource-watch`, PID 354398 at launch.
- Chain: original 88-plan repair completion event → functional proof gate →
  65-model extraction/compile/NPU-measurement/cache-cleanup rotation.
- One bounded slice of up to 12 hours after the new collection starts; remaining
  work is retained for resume. A finite queue can finish sooner. Previous 13-model
  campaign took ~5h31 for its last run (~6h including startup iterations). A 5×
  wall-time extrapolation is ~28h, **not an ETA**: this new campaign uses 24 rather
  than 72 fixture strata/model and different components/cache reuse.
- Models ≤20B parameters; stricter admission requires known root weight sizes
  ≤1.5 GB, reviewed licenses, public ungated access and sufficient effective RAM.
  Unknown or unavailable input adapters are recorded rather than forced.
- Shared raw data/caches/artifacts cap 100 decimal GB, 2 GiB admission margin.
  No existing evidence is deleted. At most 20,000 primary accepted observations.
- CPU uses 90% of effective allocation, bounded by RAM; compiler children are
  independent processes. CPU compile/extraction drains before NPU timing windows.
  NPU lease remains exclusive for performance data.
- Real typed Gated MLP and eval Conv/BN/ReLU modules can now be captured from HF
  modules, checked against an independent oracle after reservoir selection and
  routed through the same tested L2 generators. L1 approximation tolerance is
  explicit; no dtype-only claim of FP32 accumulation or vector/contraction engine.
- Each model's owned HF cache is cleared using installed `hf cache` CLI after
  readers exit and independent CAS fixtures are retained. Shared token/model
  caches are untouched. No LLM calls occur in the per-model/configuration loop.
- Failed compiles, crashes, timeouts and unsupported/stateful structures retain
  reproducers/gaps and do not become latency Y. Safety failures stop the campaign.

## Disk protection

At handoff `/root` had only ~5.32 GiB free; the data mount had ~2,192 GiB free and
`/` had ~388 GiB free. All large data/download/compiler paths use the data mount.
The new collector checks physical reserves at admission. An independent watcher
checks every 300 seconds and writes both owned stop files if `/root` drops below
5 GiB, `/` below 20 GiB, the data filesystem below 20 GiB, or the shared data cap is
reached. It does not delete files or terminate unrelated jobs.

## Stop and resume

Stop current repair and queued/running expansion from any SSH-capable terminal:

```bash
ssh furiosa-npu 'bash /root/TPLMachine/stop-collections.sh'
```

Workers check stop requests every five minutes, with bounded native-child cleanup.
Chat messages are not read by the server. SSH/Codex disconnection does not end the
supervisors or worker sessions. Codex need not poll while the server works.

For later inspection read `handoff.json`, `progress.json`, `result.json`,
`resource_watch.json`, `reports/coverage_report.json`, `reports/failure_index.jsonl`
and job receipts under the data root. `jobs wait JOB_ROOT` waits for a kernel event.
The exact non-secret environment is `campaign.env` under that root. To resume after
the existing supervisor exits, source it, enter the frozen work directory and run
`python -m tplmachine.research.diverse_collection run ROOT --deadline EPOCH` through
`research.jobs start` with a new job directory. Keep the frozen manifest/source and
original evidence, clear stop only deliberately, and issue a new control deadline.
No retries overwrite accepted measurements; a campaign lock refuses overlap.
