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

## Librarian qualification and automatic use

`hf-librarian optimization-check PLAN --source TCLMACHINE_SOURCE --output NEW_ROOT`
requests a wave-boundary pause and starts a detached supervisor. It waits on the
manager lock and process-completion events; no LLM polling or paid calls occur.
Existing model config snapshots supply real admitted layer sizes, not downloaded
weights or claims of full-model inference. Families are interleaved so attention
cases cannot hide MLP/normalization failures. Fixed-budget, cold adaptive, cached
adaptive, selected-artifact export, and a fresh bound-runtime check run serially.

An exact shape requires fresh gates, selected-runtime validation, and selected
implementations within 3% of the fixed reference's best recorded mean. Benefits
are judged by the declared objective: optimization turnaround (at least 20%
reduction), failure containment (verified crash/timeout/orphan isolation, allowing
up to 10% preparation-time cost), or separately verified new inference gain.
Meeting any intended objective permits consideration; every metric need not improve.
A small slowdown can therefore be accepted for proven safety, without trading away
numerical or NPU evidence. The limits are explicit conservative defaults, not
universal user-independent definitions of negligible cost. These small-run filters are operational screening rules, not
formal statistical proof. Qualification binds source and device/SDK/protocol;
changed shapes or SDK/source automatically use the existing comparison path.

The librarian's normal after-wave portfolio hook reads `adaptive-qualification.json`
under its portfolio root automatically. No separate user optimization call is
needed for qualified cases. Unsupported/unqualified cases use the existing path;
an adaptive incident is recorded and falls back locally. The existing selected
artifact/binding interface is shared by both optimizers. No tuning runs in forward.
The qualification job leaves the corpus paused for review, then the normal
`continuous resume PLAN` reuses attempted contracts. No HF cache was removed:
this qualification consumes already prepared small configuration snapshots.

The validation also rechecks the existing two-block joint/split Torch/TCL race.
Other offline Playground rankers (ridge/RBF/nearest/hybrid/e-graph/opening league)
remain separate unless a fresh executable adapter and hardware benefit are
available. Offline scores alone cannot activate them. Existing boundary-fusion
integration is preserved; no duplicate optimizer or replacement TCL is introduced.
