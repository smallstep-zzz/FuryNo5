# Core ATen round 5 handoff

This note records the shared-rule coverage work for a maintainer taking over
the current branch.  It is intentionally scoped to Core ATen inference
contracts.  It does not certify all shapes, graph placements, or training
overloads.

## Branches and revisions

| Repository | Branch | Required revision |
| --- | --- | --- |
| FuryNo5 | `feat/aten-coverage-probe` | `081cb60` or newer |
| fxbX | `feat/native-output-boundaries` | `378f762` or newer (rank-axis returns); `ba3b56a` for earlier features |

Neither branch has been merged into `main`.  Keep the producer and consumer
branches paired while testing return-boundary features.

## Test entry points

| Purpose | File | What it covers |
| --- | --- | --- |
| Core inventory and static admission sweep | `tplmachine/research/core_aten_probe.py` | The fixed 192-overload Core ATen sample, with one representative input per usable dtype |
| CLI wrapper for the inventory sweep | `tplmachine/research/core_aten.py` | `snapshot`, `probe`, `triage`, and `report` commands |
| Focused NPU acceptance harness | `tests/hardware/feature_acceptance.py` | Build, fresh package load, five changed-input comparisons, Furiosa trace audit, and CPU-route rejection |
| Focused shared-family fixtures | `tests/hardware/probe_core_aten_extended.py` | Indexed updates, pooling, `nonzero`, embedding bag, tangent, FFT, and related contracts |
| Integer prefix-scan unit tests | `tests/test_prefix_scan.py` | Static DSL and CPU reference properties for the existing int32 route |
| Floating prefix-scan research probes | `tests/hardware/probe_prefix_sum_candidate.py`, `tests/hardware/probe_prefix_scan_full.py`, `tests/hardware/probe_prefix_scan_accuracy.py` | Experimental paths only.  They are not registered default rules. |
| Producer-side evidence summary | `docs/evidence/core-aten-round5/README.md` | Accepted NPU scope, evidence links, and the remaining blocked groups |
| Consumer output-boundary tests | `../fxbx-checked-index-20261127/tests/test_output_boundaries.py` | Views, caller-owned outputs, compact indices, complex views, and packed int64 reconstruction |

## Local checks

Use a Python environment with the FuryNo5 dependencies and make the paired
fxbX checkout importable.  This is the minimal focused suite, not a
whole-model campaign.

```bash
cd /path/to/furyno5-aten-coverage-check
PYTHONPATH="$PWD:/path/to/fxbx-checked-index-20261127" \
  python -m pytest -q tests/hardware/test_* tests/test_prefix_scan.py

cd /path/to/fxbx-checked-index-20261127
PYTHONPATH="$PWD" python -m pytest -q tests/test_output_boundaries.py
```

Regenerate the static coverage report after a shared-rule change.

```bash
cd /path/to/furyno5-aten-coverage-check
PYTHONPATH="$PWD:/path/to/fxbx-checked-index-20261127" \
  python -m tplmachine.research.core_aten probe \
  --out ../reports/core-aten-probe-YYYYMMDD/after-change
```

The report is an admission and triage result only.  It must not be described
as an NPU result.

## Small NPU validation

Use the current checkout pair on an idle server.  The harness requires an SDK
Python, a Furiosa device, and no CPU fallback.  Do not replace this with a
plain compile-success check.

```bash
cd /path/to/furyno5-aten-coverage-check
export PYTHONPATH="$PWD:/path/to/fxbx-checked-index-20261127:$PWD/tests/hardware"
export FURYNO5_COMPILE_TIMEOUT_S=0

python tests/hardware/probe_core_aten_extended.py \
  --family real-fft --dtype float32 --out /root/.cache/fury/real-fft --workers 2

python tests/hardware/probe_core_aten_extended.py \
  --family embedding-bag --dtype float32 --dtype bfloat16 \
  --out /root/.cache/fury/embedding-bag --workers 2
```

`FURYNO5_COMPILE_TIMEOUT_S=0` means no artificial timeout.  Use it only for a
known bounded fixture on an available server.  A long-running whole-model
compile needs its own receipt and must not be mistaken for a failed job just
because CPU use drops.

An accepted case needs all of the following.

1. Package creation succeeds.
2. `GraphFXB` reloads the package in a fresh process.
3. The numerical comparison passes over all fixture variants.
4. The official Furiosa trace confirms every expected compute graph.
5. The trace has zero `run_by_cpu` events.

## Verified additions in this round

`55de63f` adds a bounded FP32 last-axis `_fft_r2c` route and pairs it with the
fxbX complex boundary from `ba3b56a`.  NPU fixtures on server 5 passed all
three normalizations for width 8.  The largest observed absolute errors were
below `5e-7`, with one confirmed NPU graph and zero traced CPU routes per
fixture.

Earlier commits in the same branch cover storage-proven output views, exact
caller-owned `out` buffers, bounded `nonzero`, a single unweighted embedding
bag, checked indexed updates, pooling with indices, `col2im`, and several
pointwise/reduction families.  See the evidence README for their exact input
contracts.  Do not widen one of these contracts without a new NPU fixture.

## Current remaining fully blocked overloads

The static report at `round7-after-rank-axis` has nine fully blocked sampled
overloads.  `sort.default` left the list in this round (see the rank-axis follow-up).

| Group | Overloads | Status and next safe step |
| --- | --- | --- |
| Floating scan | `cumsum.default` | FP32 needs the PyTorch accumulation contract.  A bool-to-int32 attempt compiled for more than 180 seconds on a 5x5x5 fixture, so it remains unregistered.  First lower compile complexity, then rerun numerical checks. |
| Dynamic arithmetic | `fmod.Tensor`, `remainder.Tensor`, `pow.Tensor_Tensor` | The public SDK rejected direct tensor forms.  Scalar, static power-of-two routes are already qualified.  A tensor rule must preserve zero, NaN, infinity, signed-zero, and negative-divisor semantics. |
| Product | `prod.default`, `prod.dim_int` | An experimental NPU route produced NaN where PyTorch returned zero or infinity and flushed FP32 subnormals.  Do not revive it without a stronger IEEE contract. |
| Random state | `rand.default`, `randn.default`, `randperm.default` | The SDK graph repeated identical output across calls.  A correct solution requires explicit generator state ownership, not a stateless TCL candidate. |

## Rank-axis follow-up

`tplmachine/extrema_reduction.py:normalize_rank_axes` moves a non-final
`sort`/`topk` axis last so the verified final-axis rule applies.  The fused
first-axis kernel had timed out in planning.  The index result comes back as
`index64_view` (widen then view) and needs fxbX `supports_index64_views`.

```bash
python tests/hardware/probe_core_aten_extended.py \
  --family ranking --dtype float32 --dtype bfloat16 \
  --out /root/.cache/fury/ranking --workers 1
```

Server 5 passed all eight ranking cases: `docs/evidence/core-aten-round5/rank-axis-5.json`.
BF16 runs with `--workers 2` lost profiler spans (`invalid trace reference
time`) and failed the trace gate despite exact numerics.  Use `--workers 1`
and rerun before treating a trace-gate failure as a route failure.

The static probe (`round7-after-rank-axis`) admits `sort.default` for FP32
and BF16; int64 and bool samples stay unadmitted, so it is `mixed_results`.
Fully blocked overloads went from 10 to 9 and no admitted overload regressed.
Server 5 runs it from a separate venv that shares `furiosa02`:
`/root/.cache/fury/aten-test-venv` (adds `pytest` and `expecttest`).

## Guardrails

- Add a shared ATen contract or graph transformation.  Do not add a model-name
  branch.
- Keep producer and consumer schema changes backward-capable through declared
  capabilities.
- Do not commit a rule based only on static admission or an EDF file.
- Preserve the existing verified baseline when a candidate is slower, fails to
  compile, changes output ABI, or misses numerical tolerance.
- Update `docs/evidence/core-aten-round5/README.md` and rerun the static probe
  whenever a blocked group becomes admitted.
