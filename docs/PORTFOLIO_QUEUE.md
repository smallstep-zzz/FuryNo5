# Integrated candidate competition and affected-contract retuning

Stages6–7 add an opt-in improvement queue, not a serving replacement.

```bash
python -m tplmachine.research.portfolio enqueue --root QUEUE --shape 1 128 256
python -m tplmachine.research.portfolio discover --root QUEUE --wave COMPLETED_WAVE
python -m tplmachine.research.portfolio drain --root QUEUE --limit 1
python -m tplmachine.research.portfolio status --root QUEUE
```

The currently executable family is a closed synthetic two-block BF16 SiLU gated
MLP with independent weights. Official split/synchronized, split/deferred-sync,
whole Torch and existing whole TCL implementations compete. Static shape,
per-operation precision and memory admission are explicit. Config-derived shapes
are not actual transformer-layer adjacency. No new general ATen support is claimed.

The core evaluator was moved from Playground; the old entry point reexports it.
Independent CPU reference/signal-quality checks and official per-artifact NPU trace
are required. Thirty rotated timing blocks keep compilation, preparation, profiling
and admission wait outside timing. Prefer official whole Torch; custom TCL must
also beat that stronger control by5%. Results are proposals, not serving promotion.
The log-ratio screening heuristic is not a formal sequential confidence guarantee.

One exclusive coordinator drains bounded jobs; the existing shared NPU lock remains
mandatory. Failed/timeout attempts retain logs and receipts. Interrupted tasks are
not silently retried when orphan execution cannot be ruled out. No LLM calls.

## Stage7: scoped changes

Queue identity includes a complete region contract, SDK/device environment and
candidate source snapshots. Origins/model names do not duplicate equivalent work.
`registry_snapshot` and `retune_requests` compare each contract to its prior snapshot.
An identical snapshot adds no work. Source changes recheck applicable closed-MLP
contracts; environment changes invalidate comparisons. An exact-contract registry
addition/removal affects only that contract; unrelated contracts keep their receipt.
Pending superseded versions are skipped; prior measurements are never overwritten.

Optional `QUEUE/implementations.json` uses the existing Registry entry schema.
A newly registered implementation without an executable portfolio adapter is
reported blocked, not silently compared using a built-in or claimed supported.
Arbitrary new kernel ABI/plugin loading and production winner integration remain
separate work. The current runner can evaluate updated built-in TCL source directly.

## Librarian integration

Set `portfolio_root` in the continuous plan and optionally
`portfolio_jobs_per_wave` (default1, maximum5). After the wave and training children
have drained, the manager discovers eligible source-config shapes and processes
bounded comparison work. Drain refreshes already known contracts for source/registry
changes even if the current wave contains no new eligible shape. Corpus children
are not running during this performance comparison. Failed competition is recorded
in `portfolio-receipt.json`; it does not abort unrelated corpus collection.

Before enabling, pause at a wave boundary. Resume the detached manager after a small
competition passes. One-shot completion verification replaces agent polling.

## Evidence 2026-11-09

Stage6 actual RNGD: shape[1,128,256], all four variants passed numerical/trace gates;
whole Torch selected,17.71% faster than deferred-sync split. No custom TCL promotion
or full-model speedup claimed. Registry exact-match invalidation/dedup tests are
SDK-free; a later live run validates the queue and current built-in implementations.

When no new corpus shape remains, the idle manager also imports eligible preserved
config features and drains this queue before its normal event/5-minute input wait.
Portfolio-only TCL changes do not change the single-mm corpus signature: its prior
signature is retained as a migration baseline, while generator/mm/collect changes
still invalidate corpus work. This prevents a new MLP implementation from replaying
every already collected mm shape. Pause requests skip new comparison admission.

Stages8–11 add exact selected-artifact reload/trace validation and typed residual,
LayerNorm and unmasked attention races. See [the implementation and evidence](STAGES8_11.md).
A candidate comparison no longer suffices for task success if its selected reload
fails. Direct registry entries without executable bindings still remain blocked.

Obsolete pending versions are superseded before applying a drain job limit, so
a backlog of changed snapshots cannot consume every slot without NPU work.
