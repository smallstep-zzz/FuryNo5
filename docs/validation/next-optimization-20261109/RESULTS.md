# Next optimization round — 2026-11-09

## Adopt: reject unmanaged NPU contention before allocation

Confirmed on server 5: `furiosa-smi ps` reports PID 2938768 serving
`furiosa-ai/Qwen3-8B-FP8` on npu2 cores 0–7, port 8000. The process does not
participate in the research lease. The staged admission check returned
`blocked_external_owner` before running any device work. The service was not stopped.

`research.npu_lease` now checks the public SMI process table after obtaining the
canonical file lock. Other PIDs, unavailable SMI, or unrecognized tables cause a
transient `BlockingIOError(EBUSY)`, not an unsupported-model result. Existing fault
isolation classifies this as `resource`; it must not become a deterministic cache entry.
The admission time is part of `wait_s`, outside measured kernel execution.

Six lease tests pass: table parsing, unknown/unavailable SMI, foreign owner rejection,
blocking lock acquisition, and inherited-lock inode/ownership preservation.

Scope and limits: the check is conservatively host-wide, so another board's owner also
blocks standalone research. Inherited scheduler leases trust their parent's admission.
External tools can still acquire hardware after the snapshot: this is an admission
check, not an SDK-wide lock. It does not prove physical HBM capacity or fix an allocator.

Hypothesis only: unmanaged concurrent ownership may explain some earlier intermittent
2048-byte allocation failures. No causal A/B test was performed.

## Adopt for strict Qwen: remove optional warm profiler contexts

FHA initially staged an opt-in `FURIOSA_WARM_COMPACT_SPANS=1` candidate.
CPU-only alternating microbenchmark on server 5: 20 blocks, 5000 calls/block;
full context mean 10689.19522 ns/call, disabled context 719.49496 ns/call.
This measures context overhead only, not model latency or NPU throughput.
First-call spans, explicit `FURIOSA_TORCH_PROFILE=trace`, failures, CPU fallback
handling and numerical computation are preserved. Existing host logging policy remains.

After user authorization, the native API was stopped. A new PID launched from
another SSH session briefly reacquired the board: first SDK error EBUSY, followed
by a 2034237440-byte allocation/OOM wrapper. This concrete failure was contention,
not evidence that model weights exceed HBM. After stopping the second API process,
exclusive validation succeeded. Previous unrelated allocation failures remain unproven.

Eight interleaved real-Qwen requests, 26 prompt tokens plus fixed 8 decode steps:
mean 4.238509 -> 3.593885 s (15.2% lower latency, 1.179x speedup).
Prefill 3.224778 -> 2.744313 s; 8 decode steps 1.013261 -> 0.849057 s.
All compared logits were bitexact; first answer `4`. Load 14.472 s and first
execution 137.650 s are excluded. Per-request samples are in `qwen-spans.json`.
This qualifies the default for strict `qwen35` only. Other models remain opt-in;
`FURIOSA_WARM_COMPACT_SPANS=0` restores it and explicit trace overrides suppression.

Separate full trace: 509 graph instances, 507 confirmed, zero confirmed model CPU
graphs, two unknown (embedding, text_rope). Those are not declared NPU success.
The speed comparison does not resolve missing profiling correlation.

## Feature passed: pack equal-input MLP projections

FHA's reusable `PackedGatedMLP` packs gate/up weights before device loading, using
one padded projection instead of two. It preserves SiLU and the down weight;
unsupported/bias/mixed-dtype/training contracts reject. Qwen wiring is explicit.
Actual-width feature [1,1,4096], intermediate 12288, BF16, fusion8/Single:
three inputs passed numeric/signal gates, all 8 graphs trace-confirmed, no CPU or
unknown graphs. 20 alternating blocks x16 calls: 1.073637 -> 0.729174 ms
(32.1% lower latency, 1.472x speedup). See `packed-mlp.json`.
This is not a full-model gain; whole-Qwen integration qualification is separate.

## Whole-model decision: reject concatenation, adopt shared-input pair

Concatenated GEMM failed the full-model gate: NRMSE up to.0331588, absolute error
up to.5625; all nine top1 choices matched but that is insufficient. See
`packed-qwen-failure.json`. Compiler tiling/rounding changes are a hypothesis, not
an established intermediate cause. The numeric threshold was not relaxed.

The next branch preserves the original two contraction dimensions/weight objects
and shares one padded input and runtime call. Feature: baseline1.102294 ms,
paired.747614 ms, all11 graphs confirmed with no CPU/unknown graphs. Whole Qwen:
three baseline requests3.650252 s mean vs three paired requests3.059863 s mean,
16.17% lower latency. All27 compared logit vectors bitexact. Compact spans enabled
in both. Processes ran sequentially; this is not an interleaved dual-model result.
Separate paired trace444/445 confirmed, zero CPU model routes, embedding unknown.
See `qwen-paired{,-baseline}.json` and `paired-mlp-feature.json`.

Qualified automatic default is restricted to fixed context512, qwen3_5_text,
hidden4096/intermediate12288,32 layers,SiLU, SDK2026.4.0 (all4 Furiosa packages),
without separate linear tuning. Disable via QWEN_PAIRED_MLP=0 or explicit False.
New capture metadata freezes the selected path; absent fields preserve legacy
replay. Paged and existing portable bundles are unchanged. Relative to the initial
4.238509 s series, the final3.059863 s workload is27.8% shorter, with the same
process-separated comparison limitation. No general model-quality claim is made.

Small independent embedding/rotary/linear probes confirmed all3 graphs on both
first and repeat execution, with passing numerics and zero CPU routes. That does
not erase whole-model missing spans or validate the larger embedding contract.
Generator/default/guard unit tests:5 remote CPU tests passed; warm audit tests:5
local tests passed; lease tests:6 passed. Raw logits stay on server5, outside Git.

Remote receipts:
`/root/TPLMachine/reports/next-optimization-20261109/{admission,host-spans}.json`.
Staged code: `/root/TPLMachine/next-optimization-20261109/`.

## Next experiment after the board is released

1. Use the same resident model, inputs, compiled artifacts and output limit.
2. Alternate span flag 0/1 over repeated warmed requests; preserve output equality.
3. Collect a separate full trace run, confirm NPU execution and distinguish CPU host work.
4. Report request latency separately from startup, admission, compilation and profiling.
5. Promote only if model-level benefit is material; otherwise retain in experiments.

Large-shape fusion and embedding evidence require their own numerical/trace gates;
do not mix them into the span experiment or change the successful fusion8/Single path.
