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

## Hold: remove optional warm profiler contexts

FHA has an opt-in `FURIOSA_WARM_COMPACT_SPANS=1` candidate, disabled by default.
CPU-only alternating microbenchmark on server 5: 20 blocks, 5000 calls/block;
full context mean 10689.19522 ns/call, disabled context 719.49496 ns/call.
This measures context overhead only, not model latency or NPU throughput.
First-call spans, explicit `FURIOSA_TORCH_PROFILE=trace`, failures, CPU fallback
handling and numerical computation are preserved. Existing host logging policy remains.

No new NPU performance or numerical result is claimed. Real-NPU paired validation,
the unresolved embedding trace correlation, and full-model impact remain pending
because the existing API owns the board. Do not enable this candidate automatically.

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
