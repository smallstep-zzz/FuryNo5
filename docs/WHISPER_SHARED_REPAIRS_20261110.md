# Whisper shared repairs after the singleton-stride fix

The36 remaining nodes were24 observed reason groups, not36 independent bugs.
Shared changes cleared metadata admission for the cached full encoder+decoder
fixture (audio features `[1,80,3000]`, decoder IDs `[1,1]`): gaps36->0.
No model-name or architecture branch was introduced.

1. **Inherited layout metadata:** a closed layout region may now materialize
   before an admitted value-only consumer whose eager output inherited that
   layout. FakeTensor propagation refreshes downstream metadata immediately.
   This evaluates metadata only. Escaping views, unknown/stride-sensitive
   consumers, actual mutations and noncontiguous external inputs retain guards.
2. **Literal integer preparation:** bounded repeat/alias/sub/diff/cumsum can be
   evaluated only from already proven static values. Arithmetic is restricted
   to bool/int32/int64 tensors; runtime input values, parameters and floating
   model arithmetic do not enter the evaluator. Buffer dependencies keep their
   existing hash guards and all byte/value-count limits remain.
3. **Advanced lookup:** one proven static nonnegative integer index into a
   BF16 two-dimensional table reuses the existing embedding EDF and bounds
   checks. General advanced indexing, runtime index tensors, negative wrapping
   and other axes remain unsupported by this route.

Small server5 SDK2026.4 NPU checks: layout propagation and static lookup each
passed5 changed-input calls with exact CPU agreement, zero SDK CPU routes and
all compute steps trace-confirmed. The current fixture's length-one static mask
also passed5 calls exactly. Static preparation is not counted as model compute.
Related CPU regressions passed before full-model compilation.

The broader length-four nonuniform static mask probe failed at admission and
is retained. Uniform/arange preparation does not encode arbitrary literal
tensors, so this patch does not establish multi-token decoder/causal-mask
support or full transcription. The successful length-one test is a separately
declared input contract, not a repair of the length-four failure.

Reproduction files: `tests/hardware/probe_static_layout_lookup.py` and
`tests/hardware/qualify_cached_model.py`. Raw reports/trace/FXB/weights stay on
server5 below `/root/fxbx_tclmachine_test/`. Full-model work runs durably in
`whisper-native-qualification-job`, with4 compile workers and5 Rayon threads
per worker, then producer-free numerical/NPU/repeat/reset acceptance. Use
`python -m tplmachine.research.jobs wait JOB` for completion; no compile deadline
is imposed. The fresh-process replay alone has a1800-second failure budget.

Full-model success is reported only after its result/summary is available.
