# High-priority optimization work — 2026-11-09

Integrated: exact loaded-program reuse (no repeated disk hash after a successful
ABI-bound load), exact deterministic unsupported compile reuse, phase/bottleneck
ledgers (including pending baselines), and bounded fresh-worker restart after SDK
resource failures. Unknown/resource/trace/numerical failures are not persistent
unsupported compiler facts. Hash validation remains mandatory on new artifact load;
fresh numerical/trace gates remain mandatory on every race. No ABI/hash alias reuse.

Real six-contract librarian requalification passed4, held2 LayerNorm importer gaps;
all admitted choices were reloaded/executed by the existing binder. Same attention
race cold5.079s vs cached3.972s, four challenger cache hits. Cached gate stage3.344s
includes SDK worker startup; it is not device latency. This exposes worker startup
as the next preparation bottleneck. Persistent cross-graph SDK residency is not
silently enabled: teardown/clock/allocator reliability needs its own qualification.

Actual Qwen3.5 legacy diagnostic:26 prompt tokens, paired full/compact+last-head
runs8.308/3.220/8.466/3.237s, bitexact final logits and answer4. This reconfirms
already implemented switches; it is NOT a new speedup attributable to this patch.
One profiled token invoked530 RunnableSequence calls and248 Runnable.execute calls;
these can be nested and are not a kernel count. io.open/JSON/_record_graph each
ran2120 times. New `diagnose` recipes prioritize bounded host-log ablation and
closed-region comparisons, without inferring model CPU fallback from CPU activity.
Official audit:506 graph/compile instances correlated,1554 NPU task events,
zero SDK CPU routes, one unknown embedding graph. This is not full NPU-only proof.
The unknown is embedding([248320,4096] BF16, token[1,1] int32); isolate it rather
than repeatedly rerunning the whole model.

FHA now generalizes warm compaction across strict-NPU models. First calls, errors,
CPU/unknown placements and explicit trace remain fully recorded; phase counters
remain exact. A real recorder test produced200 ordinary records vs2 mandatory
records, retaining200 timing counts. This is metadata I/O reduction, not a claimed
99% model acceleration. Legacy Qwen opt-out remains; generic opt-out is
FURIOSA_WARM_COMPACT_AUDIT=0; FURIOSA_TORCH_PROFILE=trace keeps the full audit.

Held in Playground: indexed DAG runtime. Same-artifact, fully guarded NPU calls
84.167µs old vs83.628µs new (~0.64%), heuristic ratio interval[.9864,1.0009]. No
reliable benefit, so production SelectedRuntime is unchanged.

Expanded boundary experiment [1,1024,4096]: after one failed small allocation,
a quiet fresh retry passed all four numerical/NPU gates. Whole Torch117.226µs,
split-deferred126.149µs, split-sync182.958µs (~7.07% vs deferred). Whole TCL116.859µs
had no convincing advantage over whole Torch. A further shape-seeded binding trial
again failed allocating2048 bytes before resident input loading. Therefore this
larger deployment expansion is HELD despite one good timing run. Physical HBM OOM,
allocator/execution-object constraints and planning are not distinguished; no
reboot/reset/SDK change was attempted. The successful existing small boundary
optimization remains in place. Resource errors are local and do not poison future
support decisions; fresh-process retry is bounded, never an endless loop.

Raw logs/traces/EDFs remain on server5. Small JSON receipts here retain both gains
and limits. This is not a whole-model universal optimizer or a new ATen operator
support claim. No new kernel was invented for an unproven missing operation.
