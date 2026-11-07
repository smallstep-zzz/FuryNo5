# Existing collection → fixed 26-model validation

This is data collection and evaluation, not weight fine-tuning or automatic predictor replacement. The 26 IDs and P1/P2/P3 order are literal in `tplmachine/research/pretrained26.py`. They are not replacements for, or the remaining part of, the original 65-model collection.

## Automatic transition

`tplmachine.research.completion_handoff` checks once every 300 seconds on the server. It requires all admitted predecessor models to have `complete.json` with `status=processed` and `remaining_candidates=0`, a final `queue_exhausted` receipt, no STOP, and an unlocked predecessor campaign lock. A crash, missing result, partial campaign, resource safe stop or expired deadline cannot trigger the next stage. A locked one-shot dispatch record prevents duplicate launch.

Both the checker and successor use `tplmachine.research.jobs`, so they survive SSH disconnection. The checker writes a small `handoff.json`; Codex does not poll it. Stop the checker with its own `STOP.json`; stop the successor with its campaign `STOP.json`. Stop checks in long child processes run every five minutes. Keep per-test timeouts and resource guards.

## Successor execution

- Freeze HF revisions, implementation classes, source dtype, file sizes, dependencies/gates, priority and architecture-group split before NPU labels. Known previously used models cannot be independent final-test models. No model substitutions and no remote-code trust by default.
- Download up to three models in independent processes, keeping up to twenty pending models. Read the original per-model HF cache directly. Never move only `models--repo`: shared `hub/blobs` can live outside that folder.
- CPU loading/extraction uses independent processes, at most two simultaneous models and four Torch threads each. A combined host memory admission gate can reduce that to one or mark a model resource-blocked. The parent never loads full checkpoint tensors.
- Reuse original pretrained loading implementations. Reject missing or mismatched pretrained state. Safetensors is preferred; a shard index must resolve every required shard. Read configs/indexes, not entire weight binaries, to determine architecture and download plans.
- Native-precision CPU forward and raw reference tensors precede BF16 experiments. Text inputs use a fixed tokenized passage, vision/audio use revision-pinned recorded assets, diffusion uses seeded native noise. Missing video/3D adapters are explicit blockers, not random-weight or image-only substitutions.
- Compile with **at most four processes × five compiler threads**, with memory safeguards. Prepare up to forty candidates on disk; NPU workers consume one at a time. Models contribute to one shared fair compiler queue; all CPU extraction and downloads finish before NPU performance windows. CPU preparation resumes after those windows. See SHARED_MODEL_QUEUE.md for the global pool and per-model result mapping.
- Reuse typed TPL rules and the strict existing numerical/trace/timing gates. A pre-label typed-rule ranking is sealed for each query, explicitly as a **baseline**, not a trained predictor. Candidate failures do not become slow Y labels. Reuse-only duplicate contracts are not independent held-out examples.
- Full-graph native-precision export/execution is a separate, guarded attempt. Initial whole-weight limit is 2GB; estimated weight+buffers+runtime must stay below 10GB. Estimates never establish actual HBM peak. The worker disables CPU fallback, checks the official trace, compares every output to CPU, and records separate prepare, transfer and benchmark times.
- Whole forward success is not KV/recurrent/generation validation or FXBEX reload. These fields remain `not_established` unless tested. No automatic quantization, SDK upgrade, REA, source-identity substitution or publication.
- Incomplete, failed and unused model caches are preserved. Completion cleanup requires zero remaining subgraph candidates and successful whole forward plus applicable state gates, and runs only at filesystem usage >=90%. Raw fixtures/traces are retained in the bulk-data volume; source/config/provenance/reports stay reproducible outside disposable storage.

## Artifacts

The new campaign is separate from predecessor datasets. It writes:

- `collection_manifest.json`: pinned fixed list, splits, formats and admission reasons.
- `dataset/models/*/cpu_validation.json`: native CPU checks and actual loading evidence.
- `dataset/models/*/prediction_seal.json`: immutable pre-label candidate order.
- `dataset/models/*/validation_result.json`: per-stage results, selection regret and unresolved states.
- `dataset/models/*/full_model/npu_validation.json`: separately audited native whole forward, when admitted.
- `reports/MODEL_MATRIX.md`, `reports/model_results.json`, `reports/FHA_SUPPORT_GAPS.jsonl`.

The feature-role report separates precompile graph/plan X from postcompile artifact metadata and measured Y. Existing features are reused; this does not claim an unimplemented Feature Engine v3. A missing model loader, input adapter or dependency is not proof of a missing TCL kernel. Only concrete missing semantic translations enter the FHA support-gap file.

## Small checks before arming

```bash
python -m unittest discover -s tests -p test_completion_handoff.py -v
python -m unittest discover -s tests -p test_pretrained26.py -v
python -m unittest discover -s tests -p test_prefetch.py -v
python -m unittest discover -s tests -p test_recheck_deadline.py -v
```

These are CPU-only tests. They do not establish support for the 26 actual models. The real runs start only after the predecessor completion gate passes. Unsupported classes, absent recorded inputs and memory limits are recorded per model; passing metadata or a CPU test never counts as NPU success.

## Server paths

Prepared source: `/root/TPLMachine/source_snapshots/pretrained26-v1`.

Successor campaign: `/root/TPLMachine/data/campaigns/pretrained26-v1`.

Transition controls/reports: `/root/TPLMachine/reports/handoffs/pretrained26-v1`.

Launch helper: `/root/TPLMachine/start_pretrained26_when_ready.py`.

The managed bulk-cache data budget is 1,000GB. Non-cache managed project data remains limited to 100GB, with physical free-space reserves on both volumes. Predictor models, source snapshots and reports are not disposable cache.
