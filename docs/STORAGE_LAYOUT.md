# Retained results vs disposable training data

The user paused collection and requested only bulk, reproducible training data in
`/root/.cache/TCLMachine`. **Reports, source, source snapshots, trained predictors,
checkpoints, model state files and exported model snapshots remain in their
original locations.** No collection/model training/NPU experiment is restarted by
this change.

## Layout

| Retained | Disposable/reproducible |
|---|---|
| `/root/TPLMachine/reports` | `/root/.cache/TCLMachine/tensors/OWNER_ID` |
| `/root/TPLMachine/source_snapshots` | `.../compiler_cache/OWNER_ID` or `shared` |
| Existing `predictors`, `checkpoints`, `model_state.pt`, `model.pt2` | `.../replay/OWNER_ID` intermediate SDK caches |
| `/root/TPLMachine/reproduction` pinned recipes | `.../training-fixtures/.../fixture.pt` large input fixtures |
| `/root/TPLMachine/current` current framework/source | `.../model_cache/OWNER_ID` future owned HF download/Xet caches |

Old metadata/campaign directories stay in place. Directory aliases preserve
existing tensor/cache references without rewriting numerical data or proof files.
Two old full-model input fixtures retain file aliases; their models and snapshots
are regular files in the original folders. Final model artifacts are not moved.
Cache-owner IDs are derived from the canonical owning metadata directory.

Activate future bulk routing using:

```bash
source /root/TPLMachine/storage.env
cd /root/TPLMachine/current
```

This sets `TPL_BULK_DATA_ROOT`, shared 100 GB accounting and physical disk reserves.
It does not restart jobs. Explicit previous `TPL_COMPILER_CACHE` paths remain
usable through their directory aliases; fresh runs default to the shared compiler
cache. HF cache bases are separate from campaign report directories, still protected
by strict ownership and lifecycle locks. Existing source snapshots are unchanged.

## Relocation and validation

The first move used directory renames on the same data filesystem (no bulk copy)
and verified cross-device input copies, completing in ~2.2 seconds. Remaining
intermediate replay folders were moved with four bounded parallel supervisors;
that pass took ~23.4 seconds. Future mixed full-model directories use whole-folder
copy/checksum verification, retaining only training input in the cache; all reports,
source/model state/exported snapshots remain in the original folder. Failed copies
retain the originals. Destination merges and protected-directory moves are refused.

`tools/relocate_research_data.py` prints its data-only plan by default; `--apply`
requires ended owned supervisors. Durable receipts are under
`/root/TPLMachine/reports/storage_relocation*.json`. No trained-model folder is
selected. Reports/sources/snapshots are explicitly protected. The earlier broad
move was rejected before execution and was replaced by this data-only scope.

Post-move checks: **2,060 retained accepted proof bundles intact, 16 fixture
reference checks passed, three model-state files remained regular original files**.
Reports and source-snapshot roots remain regular directories. At final check,
cache payload was ~5.9 GiB; globally accounted managed bytes were 15,224,148,720.
`/root` free space was 58.5 GiB and the data mount ~2,191.6 GiB. This is a snapshot
of free space, not a claim that migration alone reclaimed the difference.

## Re-create data without retaining the cache

48 compact pinned-model/measurement/provenance recipe files were copied to
`/root/TPLMachine/reproduction`, independently of disposable data. The framework,
source snapshots, provided candidate catalog and generation rules remain retained.
Regeneration needs the matching SDK/NPU and access to the pinned HF revisions;
measured timings must be measured again, never synthesized from source examples.

Use a **new** campaign metadata directory so retained results are not overwritten.
For the frozen 65-model collection, after an explicit decision to resume:

```bash
source /root/TPLMachine/storage.env
cd /root/TPLMachine/current
RUN_ROOT=/root/.cache/tplmachine-collections/rebuilt-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN_ROOT"
cp /root/TPLMachine/reproduction/collections/expanded-20261107-v2/collection_manifest.json "$RUN_ROOT/"
/root/.cache/tpl-campaign-host-env/bin/python -m tplmachine.research.jobs start \
  "$RUN_ROOT/jobs/collection" -- \
  /root/.cache/tpl-campaign-host-env/bin/python -m tplmachine.research.diverse_collection \
  run "$RUN_ROOT" --deadline "$(python3 -c 'import time; print(time.time()+12*3600)')"
```

The established metadata area is retained separately from the disposable
`TCLMachine` payload root. The pinned manifest supplies exact repositories,
revisions and sampling policy. The generator downloads, extracts, exports,
compiles, validates, measures and stores fresh data. The owned HF cache is cleared
via `hf cache` after each model. For catalog-only L2 research, follow the retained
[runbook](CATALOG_L2_RUNBOOK.md) with its pinned pack and a fresh run root.
Do not try to reuse a `complete.json`/measurement ledger after removing its raw
payload and call that regeneration. Do not delete trained results or source.

## Safe I/O improvements

- Admission uses GNU `du -sb` on Linux as a conservative upper bound including
  directory/symlink metadata and counting hard links once. On failure/non-Linux it
  falls back to the original exact scanner. The 100 GB cap and 2 GiB reserve remain.
  Detailed reporting still uses the original exact file count.
- Store-time serialized hashes are reused only while device/inode/size/mtime/ctime
  are unchanged. Fixture loading still reads and validates hashes freshly.
- Extraction checkpoints the intermediate fixture manifest every 16 selected
  updates, always writing the complete manifest on normal completion. An incomplete
  extraction is not marked reusable; per-fixture immutable files remain retained.
- CPU compilation/NPU timing isolation and numerical tolerances are unchanged.

On the paused server, three-repeat median admission scans improved **1.673s →
0.734s (~2.28×)**. This is a local I/O result, not a whole-campaign ETA/speedup claim.
Local full suite: 141 tests, four optional/platform skips. Remote Linux storage
checks: eleven passed. NPU collection remains paused.

## Candidate failure recovery

Compiler/oracle exceptions are isolated per process and saved in `failure.json`. NPU crashes/timeouts are recorded in `worker_failures.jsonl`; batches are split for attribution only after worker exit and device health checks. Repeated faults trip the existing circuit breaker.

Retained unstable or otherwise candidate-local rejected measurements are preserved and logged, excluded from training, and skipped on resume. Newly rejected observations follow the same rule. Proof/hash failures, environment mismatch, unknown rejection reasons, disk/memory limits and unhealthy devices still stop safely. Never blanket-catch integrity failures. Current running Python processes retain already imported code; updated recovery branches apply on their next launch.

Regression: `python -m unittest discover -s tests -p test_candidate_recovery.py -v`. Both local and remote tests passed.

## Parallel HF download queue and revised quotas

Three isolated download subprocesses prepare at most twenty upcoming models on disk. Checkpoints remain pinned to the manifest revision; only top-level model configs and the selected weight format are fetched. Each model uses a separately owned cache. Each model is loaded directly from its original owned HF cache; never move only `models--repo`, because current HF layouts can reference shared `hub/blobs` outside that folder. A cache is eligible for the existing `hf cache rm` procedure only when `complete.json` reports `status=processed` and `remaining_candidates=0`, with all reader/NPU workers exited. Unused, failed and partial model caches are retained. Queue eviction itself never deletes weights. All download futures are drained before entering NPU measurement windows. No next download is scheduled inside those windows.

The configured collection roots under `/root/.cache` now have a combined 1,000,000,000,000-byte data budget. Retained project data outside the cache has an independent 100,000,000,000-byte budget. These bounds cover the managed data roots, not unrelated user files in `/root`. Physical free-space reserves remain enforced. The current runtime values in `storage.env` supersede old campaign metadata that recorded a 100GB combined cap.

CPU-only regression: `python -m unittest discover -s tests -p test_prefetch.py -v`. It checks three simultaneous downloaders, a twenty-model bound, preservation of the next model during cleanup, and independent cache/project admission limits. Both local and remote runs passed. Download workers run under the existing detached supervisor and stop/deadline controls.

Cache repair regression: the original directory-move assumption broke shared blob links for SmolLM-360M. The model folder was returned to its original cache; offline checkpoint lookup recovered 1,447,317,080 bytes without downloading weights. The fake-cache test now reproduces shared-blob symlinks and verifies failed/unused cache retention and completion-gated deletion.

## No campaign end time

Use `python -m tplmachine.research.diverse_collection run CAMPAIGN --no-deadline` to remove the overall wall-clock cutoff. JSON receipts record `deadline_unix: null`; no Infinity value is serialized. Manual STOP, finite candidate queue/count, per-model windows, individual process timeouts, storage caps and memory/device safety remain active. Prefetch supports a null deadline and still bounds each download attempt to 900 seconds.

## Reclaim-aware host memory admission

Cgroup `memory.current` includes page cache. The collector credits only 50% of `inactive_file` after subtracting dirty/writeback, shared and mapped file pages, capped by host `MemAvailable`. No anonymous or active cache credit is given. Credit is disabled when 10-second PSI exceeds 0.5% or cache/pressure counters are unavailable. The existing 10%/minimum 1GiB reserve remains. Report raw availability and reclaim credit separately. This changes CPU admission only, never numerical or NPU timing acceptance. No cache files are deleted and no global `drop_caches` is issued.

Regression: `python -m unittest discover -s tests -p test_memory_reclaim.py -v` (three tests passed locally and on the server). An owned-worker handoff waits for the current compiler exit before replacing the collector, so completed artifacts are reused rather than cancelled/rebuilt.
