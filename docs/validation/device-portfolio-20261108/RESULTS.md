# Device portfolio: measured limits and implementation

Confirmed:20 official RNGD whole-MLP cost estimates across10 shapes; no new NPU execution in this sweep. No physical device ceiling or new full-model speedup is established.

| Rows | Hidden | Intermediate | Baseline cycles | Selected cycles | Estimated cost reduction |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 256 | 11203 | 8096 | 27.73% |
| 4 | 128 | 256 | 3436 | 2930 | 14.73% |
| 16 | 128 | 256 | 3549 | 3005 | 15.33% |
| 32 | 128 | 256 | 3585 | 3129 | 12.72% |
| 1 | 256 | 512 | 3608 | 3245 | 10.06% |
| 4 | 256 | 512 | 3753 | 3358 | 10.52% |
| 16 | 256 | 512 | 3921 | 3518 | 10.28% |
| 32 | 256 | 512 | 4130 | 3992 | 3.34% |
| 1 | 1024 | 4096 | 21526 | 20925 | 2.79% |
| 128 | 1024 | 4096 | 35647 | 32286 | 9.43% |

First collection: 7.290s;20/20 estimated, zero unknown, zero NPU calls. Independent repeat: 0.687s;20/20 cache hits. Graph searches took 0.523–0.664ms on the server. These are experiment/search durations, not inference latency.

Costs come from public TCL whole-MLP expressions under tcc/compiler2026.4.0 and target renegade-8pe. They do not describe the old Torch artifact bytes. Packed static weights are a warm-state precondition; setup and numerical/NPU acceptance remain unvalidated for these new expressions. No estimate is converted to ns or tokens/sec. Compiler tactics may differ by shape; monotonic cost extrapolation is not assumed.

## What the limits mean

- The existing8-template live competition found the same packed winner:0% additional improvement. Accepted8 compositions had56 trace-confirmed graph invocations;2 mixed compositions remained unknown and were excluded. See [live result](../opening-league-20261108/live-summary.json).
- The new real cost book has2 whole-region implementations per shape and no measured adapter/transfer costs. This is a small registered space, not an exhaustive graph/ISA search.
- Only RNGD/MLP has real observations here. CNN, Attention, Pooling, Merge and Warboy have zero collected observations. The generic matching/search logic for those families is unit-tested, not device-validated.
- Unknown workspace in every static observation prevents a hard memory-budget admission. Logical memory estimates are not HBM/allocator measurements.
- Serial region sums omit overlap, host launch time and contention. Per-op timings alone cannot establish the ceiling of a whole model. Whole compiler baselines and fresh whole-graph checks remain necessary.
- Scope-optimal means optimal among enumerated, registered, compatible serial-cost combinations. Region/state/queue budgets can truncate search; the tool reports this instead of promising a global optimum.

## Delivered mechanics

1. Exact device/SDK/compiler/precision-scoped cost books with provenance and separate official-cycle/measured-ns domains.
2. Model-name-independent semantic subgraph keys, connected region matching, original alternatives, fused alternatives and safe pure dead-branch removal.
3. Global best-first cover search with explicit layout conversions, fan-out preservation, memory gating and bounded queues.
4. Immutable graph/book/source/evidence proposal hashes plus logical binding hints; proposals are not deployment seals.
5. A parallel4-worker official sweep and source/tool-keyed cache; no per-setting LLM, model download or weight training.

## Reproduce without SDK or NPU

```bash
python -m optimization_playground.device_graph \
  --graph docs/validation/device-portfolio-20261108/graph-example.json \
  --book docs/validation/device-portfolio-20261108/book-example.json \
  --output /tmp/fresh-device-plan.json
```

This reads a small real two-record book. It proposes the packed expression with27.73% lower estimated cycles. The logical-to-kernel argument adapter is still unvalidated; this command does not compile or execute it. See [full usage/constraints](../../../optimization_playground/DEVICE_GRAPH.md).
