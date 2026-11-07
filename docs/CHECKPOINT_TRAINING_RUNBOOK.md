# Collection checkpoint → shared repair → predictor comparison

Collection is paused by `STOP.json`, never by deleting caches or completed measurements.
Stop the successor handoff as well. Let owned in-flight children exit and confirm the
collector's `stopped_by_request` receipt before indexing data.

```bash
python -m tplmachine.research.checkpoint_training inventory CAMPAIGN CHECKPOINT
python -m tplmachine.research.checkpoint_training fit CHECKPOINT TRAINED_MODEL_DIR \
  --baseline PREVIOUS_PREDICTOR_DIR
python -m tplmachine.research.repair_checkpoint CAMPAIGN NEW_REPAIR_DATA_DIR --per-cause 2
# Reuse the same implementation; retest only the remaining root cause.
python -m tplmachine.research.repair_checkpoint CAMPAIGN NEW_AXIS_DATA_DIR \
  --per-cause 2 --causes normalization_axis_capture
```

All paths are explicit. Existing output directories are refused. Use the actual SDK
interpreter and a detached `research.jobs start` supervisor on the NPU server.
`research.jobs wait JOB` waits for kernel completion events; no LLM status loop is needed.
Do not run training/CPU tests alongside NPU performance measurements.

## Mechanical failure triage

`failure_groups.json` groups by root cause, then keeps complete contract/plan-specific
representatives and original job paths. PIDs, addresses and timestamps do not create
new implementations. Shape/dtype/layout/precision/SDK constraints must remain in each
subgroup. Implement one shared rule, verify representative boundary cases, then expand
regression across its matching subgroup. A representative pass does not establish that
every old failure now passes. Unknown errors remain explicit and are not called TCL gaps.

Implemented shared repairs:

- Biased BF16 `aten.addmm` importer gap: public TCL contraction + fused bias + final BF16
  commit, adapted from installed official convolution/contract examples. Keep FP32
  accumulation through bias; no intermediate BF16 matmul rounding.
- Native normalization import gap: public arithmetic decomposition with implicit dtype
  downcasting disabled. Verify against the exact CPU/fixture oracle.
- Overridden `LayerNorm` capture: verify observed output against trailing/channel-axis
  public references; record channel axes only on an unambiguous exact match. A class
  name alone is insufficient. Retained malformed fixtures need verified migration or
  recapture into a new query, never an in-place config edit.
- BF16/FP16 separate-bias candidates change rounding semantics: exclude invalid proposals
  and reject explicitly requested old invalid plans. Keep original evidence.
- Empty single-graph trace: at most three fresh profile invocations outside timing,
  retaining every trace. Any CPU model route immediately stops retries. Persistent
  missing trace remains unknown, including no-op/layout-only cases.
- FP32 inputs prohibit implicit compiler downcasting. Strict compile/execution must
  pass; an unsupported case stays unsupported rather than silently running BF16.

## Training and honest comparison

Inventory verifies numerical/completion/NPU trace/proof hashes, excludes timing outliers,
deduplicates exact graph/input/environment bindings, and selects one environment scope.
It stores small file-path indexes rather than an oversized JSON tensor/evidence dump.
Raw data stays on the remote server; trained predictors stay outside the cache.

Canonical query and architecture overlap with training (including the previous model's
training set) is removed before validation. Ranking groups additionally bind exact inputs,
so different weights/activations are not treated as comparable schedule variants.
The remaining validation architecture groups are deterministically split into model
selection and untouched comparison groups before fitting. Original final-test labels
are not opened. A tiny synthetic CPU training/reload test runs before hardware-data
fitting; it is not NPU data. The real fit also requires a fresh-process reload.

Compare old predictor and validation-selected new predictor on the same held-out
measured candidates. Report regret, errors, ties, group counts and baseline. This
measures predictor quality, not end-to-end model acceleration. No automatic production
promotion or claim of statistical significance from a few held-out architectures.

## Resume without duplication

`resume_manifest.json` records all source revisions, completed/partial/unstarted models
and retained extraction paths. Preserve the collector's exact source snapshot and
environment: `source_closure` is part of measurement identity. The original checkpoint
can resume under that snapshot and will reuse completed candidate/proof hashes.

Source-changing TCL repairs use a separate campaign/scope. Do not point new code at
an old measurement directory, remove integrity checks, rewrite old measurements, or
mix the two scopes into a single predictor. After explicit approval to resume, archive
the manual stop marker and launch under the saved environment. Keep successor STOP
markers until its own resumption is requested.
