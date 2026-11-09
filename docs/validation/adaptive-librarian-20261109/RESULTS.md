# Goal-aware librarian qualification — 2026-11-09

Decision: automatically use adaptive racing/fault domains for four exact qualified
contracts in the normal librarian after-wave portfolio path. Keep two LayerNorm
contracts on the established path. No separate adaptive command is needed there.

All actual runs used RNGD, fusion8/Single, BF16 and disabled model CPU fallback.
The corpus paused after wave249; no data or active compilation was discarded.
HF config snapshots provided real admitted dimensions (not whole-model weights).
No new HF downloads/cache deletion or paid LLM calls. Six contracts were tested;
four passed fresh numerical/NPU gates, exact artifact export and separate bound
runtime validation. The two LayerNorm baselines were refused by the SDK importer
(marker_ops.rs:23 / dfg_import/mod.rs:608); fixed decomposition still works. This
is one shared failure class, not evidence of two different missing TCLs.

| HF config source | Closed region shape | Fixed prep+search | Cached adaptive | Decision |
|---|---|---:|---:|---|
| NVIDIA Nemotron3 Nano4B | attention1×16×128 |5.78s|4.09s|adopt|
| facebook/sapiens2-matting-1b | residual MLP1×1536×6144 |18.14s|4.67s|adopt|
| NVIDIA Nemotron3 Nano4B | attention1×64×128 |105.72s|4.43s|adopt, fixed elapsed outlier|
| Qwen2.5-0.5B-Instruct | residual MLP1×896×4864 |18.51s|4.22s|adopt|
| ESM2-35M / ESM2-150M | residual LayerNorm widths480/640 |5.40s/5.19s|baseline unverified|hold|

Elapsed values include process startup/compilation/profiling, not inference speed.
The105.72s fixed run is an outlier and cannot justify a general24× speedup claim.
All four adaptive winners were official, equal to the fixed reference's best mean
(ratio1.0). Thus there is no new kernel-speed improvement claim. Benefits meet the
search-turnaround and failure-containment objectives. Accuracy and fresh execution
proof remain mandatory; stability can justify a small cost rather than requiring
every metric to improve (see optimization_goals.py and ADAPTIVE_OPTIMIZATION.md).

Linux crash and timeout isolation/recovery passed. Killing the parent also killed
its persistent worker, preventing an orphan NPU lease. Safety proof binds the exact
fault-domain source SHA. Normal after-wave-hook test used a separate inactive
coordinator while the real corpus remained paused, and exercised the real canonical
NPU lease. It used optimizer=adaptive, no fallback, and passed selected-runtime
binding. `hook.json`, `safety.json`, and `result.json` retain small summaries; raw
traces/artifacts remain under /root/TPLMachine/reports/adaptive-librarian-20261109.

The existing two-block MLP competition was also rerun: whole Torch won with17.39%
and21.26% lower complete-call time than split-deferred at rows1 and16 (hidden128,
intermediate256). This reconfirms existing boundary fusion; no new TCL supersedes it.
Unproven standalone TCL replacements, offline e-graph/RBF/ridge/nearest/hybrid
rankers and opening-league proposals remain in Playground pending their own
executable-context benefit. Offline ranking alone does not justify promotion.

Limits: small stateless region coverage, few repetitions of complete optimization,
heuristic selection screens, no whole-model speed claim. Qualification is exact
source/environment/shape scoped; other conditions retain the established path.
