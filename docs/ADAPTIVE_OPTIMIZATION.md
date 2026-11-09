# Adaptive optimization adoption

Decision: adopt both budget-aware racing and candidate-local failure domains as
an explicit research command, not the default runtime selector. Uncertain results
retain the verified incumbent. Production serving and existing optimizer defaults
are unchanged. No core module depends on the Playground package.

```bash
python -m tplmachine.research.adaptive_sdk --family attention_qkv --shape 1 16 16 \
  --artifacts /path/to/cache --paused-service /path/to/paused/service --output spec.json
 tplmachine adaptive-optimize --spec spec.json --output first
 tplmachine adaptive-optimize --spec spec.json --output second --cache first/compile-cache.json
```

The SDK adapter requires a drained managed service and takes its manager lock and
the canonical NPU lease. For independent isolated experiments, use a dedicated
inactive service directory; this does not stop other campaigns or replace their
locks. SDK callbacks are trusted local code, not an untrusted-code sandbox.

Reuse keys bind source closure, exact fixture/input/ABI, device/SDK and protocol.
Compile cache is reusable; numerical and trace gates are fresh. Paired resident
calls exclude compile, load, profiling and admission. Four initial pairs are a
pilot; screening requires at least 12, up to 30. Heuristic intervals do not provide
calibrated statistical guarantees. Estimates order candidates, never prove speed.
Failures have candidate-local bounded retries/circuits. A crashed worker is
restarted; SDK imports and programs persist only within a graph race.

## Validation on 2026-11-09

Four focused control-flow tests pass: exact reuse/exploration, crash/timeout
isolation, worker reuse/restart and continued processing of another candidate and
graph. They are synthetic tests, not performance evidence.

Actual RNGD pilot: attention_qkv, shape 1x16x16, BF16, fusion8, Single mesh,
CPU fallback disabled, existing furiosa02 SDK environment unchanged. Official,
decomposed and TCL variants all passed independent numerical/signal gates and
fresh official trace gates on each of two runs (six graph gates total). Each
challenger collected 30 fresh paired samples per run. Neither had sufficiently
clear advantage; both races correctly retained official.

First run: baseline preparation 4.690s + candidate race 2.953s = 7.642s.
Cached run: 3.030s + 1.072s = 4.102s; four challenger stage cache hits and baseline
compile reuse. This is an observed cold/cached turnaround comparison, not a
controlled general speedup or improved kernel-throughput claim. Fresh traces have
different hashes between runs. Exact receipts: reports/adaptive-integration/.
Raw traces and artifacts remain on the server under /tmp/tcl-adaptive-validation;
they are temporary and not copied into the source repository.

Whole-model performance, more shapes and automatic runtime promotion remain
unvalidated. Explicit research adoption allows this path to be exercised now
without assuming the heuristic is a universal replacement for fixed-budget runs.
