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
