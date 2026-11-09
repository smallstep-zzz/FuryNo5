# Stages8–11: execution binding, dense ATen, diagnosis and new region families

## Stage8 — measured artifact to actual execution

`portfolio_binding.seal()` records the measured winner, artifact hash, fixture,
shape and exact SDK/device environment. `tclmachine.load_portfolio_plan(ROOT)`
loads only that artifact; forward performs no selection or compilation. Split
plans preserve required intermediate synchronization. Caller owns the common NPU
lease. A decision is not a license to replace unrelated model layers.

The portfolio queue now separately validates winner reload in a fresh process,
30 repeat calls, CPU oracle and official trace. A comparison can pass while its
binding validation fails; the final task is then failed, with both receipts kept.
No serving plan is automatically modified.

Actual SDK2026.4 RNGD evidence: closed two-block BF16 MLP [1,128,256], selected
whole Torch, 30 reload-path calls, exact oracle match and official selected-artifact
trace. Initial call-only profiling hit the known SDK clock-reference error; placing
load and invocation in one exclusive official profile window obtained evidence.
This window is correctness-only, never a performance timing label. Full Qwen/SDXL
integration and arbitrary new-weight/model quality are not established by this test.

## Stage9 — explicit dense contraction adapters

Public prepared runtime now admits static contiguous BF16 2D matmul, equal-batch
3D bmm/matmul, unbiased 2D/3D linear and biased 3D linear. Bias remains inside FP32
contraction accumulation before BF16 output rounding. `None` bias is normalized
before namespace dispatch. Broadcasting, arbitrary ranks, noncontiguous layouts,
autograd and implicit dtype conversion remain rejected. CPU references require
explicit test registration; no global ATen override or CPU fallback was added.

`python -m tplmachine.research.aten_acceptance --output NEW_DIRECTORY` runs seven
fresh-process cases, including the .0625 fused-bias cancellation regression. Actual
RNGD SDK2026.4: all7 passed,30 repeated calls each, independent double oracle,
official trace and zero CPU routes. This is not full-model or dynamic-shape support.

## Stage10 — bounded bottleneck diagnosis

`tclmachine diagnose OBSERVATION.json [--cost COST.json] [--trace TRACE.json] -o PACKET.json`
creates facts, hypotheses and prioritized next actions without loading the SDK.
Trace gaps, CPU routes, numerical failures, cold start, queue wait and measured
boundary opportunities have distinct recipes. Profiler wall time is not treated
as kernel latency; missing metrics produce no performance claim. Per-UID trace
hotspots union nested intervals and require an exclusive single-artifact trace,
not a forced ATen-to-task mapping. Packets are also written by corpus phase workers
and portfolio comparisons. They recommend a finite test; they do not invent kernels.

Actual portfolio evidence produced two actionable hypotheses: deferred completion
and whole-region official compilation. Both are supported by the existing controlled
candidate comparisons, not by low SMI utilization. CPU-fallback/trace-gap diagnostics
never silently substitute for one another. No whole-model critical path is claimed
when only component evidence is available.
