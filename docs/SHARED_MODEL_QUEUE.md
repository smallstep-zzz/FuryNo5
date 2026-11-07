# Shared multi-model preparation and compiler queue

Both the original 65-model collector and the following fixed 26-model evaluation use `research.multi_model_queue.measure_models` and the same bounded `pipeline.run_queries` implementation.

```text
HF download pool: 3 processes, at most 20 model slots on disk
        ↓
Memory-admitted preparation wave: at most 2 independent model processes
        ↓  all preparation processes exit
Per-model immutable fixtures → common fair candidate queue
        ↓
Global compiler pool: at most 4 processes × 5 compiler threads
Candidates alternate between contributing models; up to 70 jobs per window
        ↓  all compiler jobs and downloads finish
Exclusive NPU phase: one artifact loaded/tested at a time, then released
        ↓
Per-model results and remaining counts → next CPU wave / partial-model resume
```

This version overlaps model preparation within a two-model wave, and interleaves compiler jobs from those models in one global pool. It deliberately does **not** run extraction concurrently with an NPU performance window, or multiply the compiler pool by the number of models. Prepared graphs and fixtures are kept on disk; the coordinator holds metadata, not full model tensors. There is a barrier between preparation and compilation as well as the mandatory CPU/NPU performance barrier.

`model_roots` maps each model identity to its existing artifact directory, so existing compatible successful measurements and compiled files remain reusable. Cross-model artifacts are never silently collapsed: even identical graph bytes/input bindings retain their model provenance. A stop preserves each model's unconsumed candidates. A smaller current memory budget reduces the compiler pool at a drained CPU boundary; it never overlaps a replacement pool with an active old pool.

## Progress and audit

- Campaign `progress.json` names all models in a preparation wave.
- `dataset/shared_queue/PHASE/progress.json` reports `models_in_window`, the separate `compile_process_limit`, candidate counts and `CPU_compile` / `NPU_execute` state.
- Candidate artifacts and numerical/trace evidence remain under `dataset/measurements/MODEL/prepared/`.
- Per-model `PHASE-result.json` reports its own remaining candidates, not the shared pool's total.
- Shared accounting records have a `compile_window_id`; compile wall time is counted once per window rather than once for every NPU candidate in that window.
- The fixed 26-model path seals all contributing models' candidate rankings before calling the shared measurement queue. P1/P2/P3 execution boundaries and data splits remain separate.

## Cache cleanup policy

HF cache cleanup begins only when the filesystem containing `/root/.cache/TCLMachine` is at least **90% used**. Below 90%, even completed model caches are retained. At high water, only this campaign's completed model slots are eligible; active lifecycle locks, unused, failed and partial models are preserved. The sweep stops once usage falls below 90%. It never touches other users' caches, tokens, raw measurements, fixtures, source, reports or predictor models.

This filesystem watermark is independent of the managed-data budgets: 1,000GB in the bulk cache and 100GB outside it. Those budgets and physical free-space reserves remain safety gates; hitting one does not authorize deletion of an incomplete model.

## Verification

```bash
python -m unittest discover -s tests -p test_multi_model_queue.py -v
python -m unittest discover -s tests -p test_cache_watermark.py -v
python -m unittest discover -s tests -p test_prepared_queue.py -v
python -m unittest discover -s tests -p test_pretrained26.py -v
```

`tests/rngd_shared_queue_smoke.py OUTPUT` is an opt-in actual RNGD check using two tiny synthetic graph identities. It requires official task traces, CPU fallback disabled and numerical checks for both identities. Its data is not eligible for training and does not establish support for any pretrained HF model. Run it with other owned producers drained and the regular NPU lease respected.
