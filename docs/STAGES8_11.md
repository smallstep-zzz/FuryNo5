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

## Stage11 — typed residual, normalization and attention regions

Added static `residual_layer_norm`, `residual_gated_mlp`, `attention_qkv` families.
`region_families` owns contract checks, finite official/decomposed/existing-TCL
candidates, a128MiB logical input+scratch admission gate and explicit preparation.
The compiler's actual peak workspace remains unknown. No autograd, broadcasting,
mask/dropout/KV state, dynamic length or RMSNorm support is implied.

Attention takes contiguous BF16 Q, transposed-K and V. Its contract rounds QK and
probabilities to BF16, with FP32 scale/softmax; it is NOT interchangeable with every
SDPA/FlashAttention precision contract. Residual normalization adds BF16 operands
through FP32 then rounds to BF16; statistics and affine arithmetic stay FP32.

Two compiler failures shared a BF16 Primitive Add boundary; residual MLP also hit
BF16 Primitive Mul with implicit conversion disabled. Public FP32 widening plus
explicit BF16 rounding repaired those boundaries without changing the oracle or
adding duplicate TCL kernels. Direct native_layer_norm remains unimportable in
this SDK configuration; auto preparation uses the verified public decomposition.

```python
import tclmachine
# CPU examples are static BF16 tensors; acquire this host's common NPU lease.
with tclmachine.prepare_region('residual_layer_norm', examples) as region:
    output = region(*(x.to('furiosa:0') for x in examples))
```

`python -m tplmachine.research.region_acceptance --output NEW_DIRECTORY` verifies
the public API in fresh processes. Actual RNGD SDK2026.4: all3 families passed
independent numerical checks, official trace, zero CPU routes,20 repeat calls and
closed-call rejection. Candidate races and sealed winner reloads also passed.
Attention's three variants were indistinguishable on the tested small shape, so
retain official. Residual's later shared-host timings are exploratory, not speedup
claims. LayerNorm has no compiled direct-native baseline, so no speedup is claimed.

The portfolio queue now discovers explicitly synthetic config-sized residual/MLP,
LayerNorm (only configs declaring layer_norm_eps), and small unmasked attention
features. These are not automatically substituted into full HF models. Source
snapshots, the original baseline and full-model promotion restrictions remain.
When corpus work is exhausted, pending region comparisons continue without a
5-minute gap; unmodified contracts are deduplicated. One environment/SMI snapshot
is reused per refresh/discovery batch instead of probing for each contract.

## Admission wait is not a model failure

The prior runtime's research use of nonblocking flock raised EAGAIN during legitimate
NPU contention. New research probes use `research.npu_lease` on the same canonical
runtime lock: kernel-blocking wait, separately recorded, or verified inherited FD.
The independent fxbX serving lock behaviour was not changed. Waiting happens before
profiling/timing. A unit contention test verifies acquire-after-release rather than
retry polling; actual public API rerun passed all3 cases. Matching Inf values are
also rejected by the shared numerical gate, never accepted as correct output.

These changes do not automatically accelerate full Qwen/SDXL/YOLO. Existing serving
plans are retained; model-level quality, history/state, memory and regression gates
are still required before applying a proposal to a real model.

Final software validation: full core unit suite and the separate librarian/FHA tests passed; see Git commits and small validation JSONs. Actual acceptance is limited to the recorded static fixtures.

Final immutable deployment: `/root/TPLMachine/stages8-11-bb57ba3`; SDK regression
ran294 tests,2 skipped, all others passed. The resumed autonomous queue completed
attention[1,16,64] comparison and exact selected-file reload with passed numerical
and official NPU trace evidence. The coordinator remained running afterward.
Small receipts are in `docs/validation/stages8-11/`; raw traces stay on the server.
