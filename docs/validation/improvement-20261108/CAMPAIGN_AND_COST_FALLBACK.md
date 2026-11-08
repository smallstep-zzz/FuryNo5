# Campaign and official-first cost fallback checkpoint

## Verified on the SDK host

- Two-model pilot: Qwen/Qwen3-0.6B and HuggingFaceTB/SmolLM2-135M-Instruct.
- Both configuration-derived BF16 projection corpora and representative initialized
  mm NPU numerical/official-trace audits passed. This is not full-model inference.
- Detached pilot supervisor completed in49.07s; CPU stages14.39s and44.10s.
  Queue/admission waits are separate, not device performance labels.
- 108 unique official-estimator observations;9 K,N groups,6 training/3 held out.
- Auxiliary compiler-cycle surrogate mean absolute log error0.363169 against
  constant baseline0.849506 on that split. This is cost prediction quality,
  not an inference speedup or independent architecture generalization.
- Actual saved XGBoost model loaded and returned5342.47144 estimated cycles for
  M,K,N=[1,1024,1024] when official unavailability was **simulated**. An available
  official123-cycle fixture passed through unchanged. This smoke does not claim
  a real compiler failure or a new hardware measurement.
- Local and actual SDK environment:37 affected TCLMachine tests passed;
  hf-librarian8 tests and FHA6 tests passed. Skill validation passed.

## Policy and ownership

Official positive finite estimates have priority. Missing values use a validated
compatible learned prior, with origin/version/error metadata. No compatible prior
means unknown. Raw official failures remain failures; generated estimates are
never training truth, selector labels, or runtime correctness evidence.

The registered prior remains outside the disposable data cache:
`/root/.local/share/tclmachine/compiler-priors`.
Pilot receipts and retained trained model:
`/root/TPLMachine/reports/librarian-pilot-20261108`.
Bulk sources/evaluations:
`/root/.cache/TCLMachine/librarian-improvement`.
Large raw data and model binaries are not committed.

FHA handles direct small repairs or starts an hf-librarian batch and returns.
CPU workers scale2→3→5 with memory admission; NPU and feedback commits use distinct
shared leases. Canonical NPU path is discovered from the actual FXBEX settings;
the host currently configures
`/root/rngd-model-forge/reports/rngd_porting/npu.lock`.
The startup check caught and rejected a different proposed lock before launch.
No paid LLM calls occur inside collection, validation, deduplication or training.

## Autonomous follow-up

Prepared10 pinned configs across Qwen, SmolLM2, TinyLlama, Phi and Mamba, with no
weight download. Plan root:
`/root/TPLMachine/reports/librarian-multimodel-20261108`.
Detached supervisor startup was acknowledged (PID2118521). This document records
launch and pilot evidence, not follow-up completion.
On the user's next status request, query that root once through hf-librarian;
do not keep an FHA/LLM polling loop alive. Review deduplicated failures only after
request, and retain reason/change/validation across at most3 repair attempts.
