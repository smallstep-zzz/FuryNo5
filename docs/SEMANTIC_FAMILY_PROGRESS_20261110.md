# Semantic-family repair checkpoint

Shared elementary math, axis reductions, composite LayerNorm and K3 Conv1d now
have numerical/NPU feature evidence. Whole MiniLM/LFM2/Whisper native-plan exports
remain blocked by index, predicate and layout/contraction contracts.

## Implemented once, specialized mechanically

- Python-scalar add/sub/mul, square, rsqrt, exact-mode GELU, SiLU and sigmoid
  reuse the pointwise generator and its static shape/broadcast/dtype guards.
  A Python scalar is not rounded to BF16 before the arithmetic. General powers,
  integer arithmetic, boolean tensor ABI and approximate GELU remain explicit gaps.
- Sum/mean share one axis-aware generator. Multiple reduction axes are permuted
  and packed into one public reduction axis. Mean keeps the sum and scale in
  FP32 before output conversion. Scalar outputs and unqualified dtype downcasts
  are rejected rather than silently changing the contract.
- Public LayerNorm decomposition reuses those families, with dense input/output
  boundaries. Omitting the output boundary propagated strided linear failures;
  restoring the native output contract fixed that regression. This path currently
  uses 11–15 compute steps: correctness is established for tested signatures,
  not a performance improvement over the SDK's native normalization.
- K3 Conv1d now gathers from time-major NTC values before window packing and
  FP32-accumulating contraction. Gathering along the innermost time axis was the
  source of the previous padding-plan failure. Qualified geometry remains BF16,
  groups=1, dilation=1, padding=1 and stride 1/2; no arbitrary Conv1d claim.

GELU uses two VE reads of one ABI input with `tk.Interleaving`; it does not add
a second user input or CPU copy. SiLU uses direct division instead of reciprocal
then multiplication, avoiding an extra rounding point. Five changed inputs in
the BF16 SiLU probe became bitwise equal to the CPU reference (previous maximum
absolute discrepancy .03125); FP32 maximum discrepancy was 2.3841858e-7.

## Evidence boundaries

The batch contains 31 distinct feature signatures, not 31 complete models or
31 unique EDFs. Each accepted case compares five changed inputs at a declared
tolerance and requires correlated official NPU Task evidence. The consumer
disables CPU fallback; traces are also checked for the SDK `run_by_cpu` route.
CPU reference calculations and host orchestration are outside that claim.
Raw traces and FXBs stay on the server; compact summaries retain their paths.
All 31 selected cases passed on server5; see
[machine-readable summary](validation/semantic-family-summary-20261110.json).
The independent nine-case GELU/LayerNorm/Conv1d acceptance rerun took 398.24s.
The 44 affected CPU unit tests passed in 2.09s on the installed Torch/SDK stack.
This is not a clean full-suite CI claim. The repository's dependency-free CI
baseline itself has missing optional Torch/NumPy failures (48 errors on unchanged
`e8058c9` in a fresh stdlib-only environment); affected new tests now skip absent
optional dependencies. That pre-existing full-suite dependency policy needs its
own repair rather than installing/upgrading the server SDK for this batch.

The C80/O384/T64 stride-2 Conv1d probe had maximum CPU difference .125. A separate
FP64 reference audit on server25 found both CPU and NPU at most one BF16 ULP from
rounded FP64, with two nonidentical values among 61,440 compared elements. This
is a measured rounding distinction, not permission to relax full-model gates.
The original evidence stays in `/root/TCLMachine_test/math-rules-20261110/`;
server25 was not accessed after the user's reservation. Server5 independently
rechecks the three Conv1d signatures and composite normalization cases.

No model-name exception, SDK upgrade, source-config rewrite, REA or per-shape LLM
generation was used. SDK2026.4, fusion8 and Single mesh remain the test baseline.

## Whole-model metadata preflight, not NPU execution

| Cached checkpoint | Previous gaps | Current gaps | First remaining condition |
|---|---:|---:|---|
| all-MiniLM-L6-v2 | 79 | 54 | int64 gather/embedding index ABI |
| LFM2-350M | 477 | 273 | predicate/bool conversion and attention graph contracts |
| whisper-tiny | 132 | 82 | strided permutation, index and higher-rank contraction |

These are producer-rule nodes, not independent root causes or SDK unsupported
operator counts. A rule may pass metadata admission and still fail compilation.
All three whole-model exports remain blocked; no full-model speedup is claimed.
Checkpoints were already cached: no HF download or in-use cache deletion occurred.

Use the CPU-only isolated cohort before another full compile:

```bash
python -m tplmachine.research.preflight \
  --factory /trusted/path/fixtures.py:fixture \
  --cases minilm lfm2 whisper --out /new/output/directory
```

The trusted offline factory returns `(frozen_model, inputs, provenance)` and must
enforce intake limits before loading weights. The tool caps models at 20B after
load, guards against compiler/device initialization, records each crash/timeout
and continues to the next case. `completion.json` distinguishes expected rule
gaps from fixture/environment/worker failures. `preflight_only=True` on
`export_model` returns `admitted_not_compiled` only before compilation/package
creation. It never certifies runtime success.

For feature acceptance use `tests/hardware/run_checked_families.py --out NEW`.
It waits for external NPU owners by process-exit event, runs bounded groups and
retains failures independently; the existing consumer owns the canonical NPU
lock. Durable `tplmachine.research.jobs` supplies completion waiting. Run only
on a server currently authorized for NPU use.

Next work is common index/predicate representation and noncontiguous/higher-rank
contracts. Do not add model-ID branches or coerce int64 indices through FP32.
