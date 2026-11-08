# Opening League: executable MLP slice and official cost screen

Confirmed: the public SDK2026.4 TCL estimator evaluates two whole MLP expressions
without NPU calls. A universal graph optimizer and an additional measured NPU
speedup are not established by this report.

| Candidate | Official estimated cycles | Evaluation wall seconds |
|---|---:|---:|
| Baseline TCL | 11,203 | 0.2053 |
| Packed gate/up TCL | 8,096 | 0.2079 |

Both evaluations together took0.4248s excluding interpreter startup. Estimated
cycle reduction is27.73%; no conversion to milliseconds or tokens/sec is made.
Shape: rows1, hidden128, intermediate256. BF16 inputs/intermediate outputs;
contraction accumulation is governed by the official TCL implementation.
Tool: tcc2026.4.0 / compiler2026.4.0; target renegade-8pe. Source/tool fingerprints
and full small results are in [official-estimates.json](official-estimates.json).

## What changed

- A concrete public Runnable loader replaces the proposed abstract execution
  backend for the supported two-block gated-MLP experiment.
- Four experts nominate deduplicated repeated-opening plans. Successive halving,
  baseline preservation, block ablations and fresh paired confirmation are wired.
- Weight residency is bounded before allocation. Artifact/environment/contract
  gates reuse the existing accepted-path implementation.
- Official per-stage traces and independent numerical checks remain mandatory.
  The first live trial admitted all8 homogeneous plans but one optional mixed
  ablation had a missing second-block trace; it stopped rather than claiming
  success. This does not demonstrate CPU fallback or a numerical failure.
- The corrected runner retries missing evidence at most3 times outside timing;
  numerical/CPU-route failures reject the optional plan without weakening gates.
  Baseline/control failure remains fatal. Tests exercise these distinctions.
- The official estimator runner reuses the existing cached cost provider; it
  does not train a new predictor or call an LLM for each setting.

## Interpretation and limits

The cost experiment re-expresses the same gated-MLP structure in public TCL.
Those sources have not passed numerical/NPU acceptance and are not the existing
Torch-generated Runnable bytes. Packed vs baseline cost is a strategy comparison,
not evidence that this league beats the previously packed implementation.
Partitioned/split costs and Python launch overhead are not included. Unknown costs
are not assigned guessed values. No production selection or core integration occurs.

The corrected live experiment completed. The8 homogeneous compositions passed
numerical/official-trace checks (56 accepted graph invocations,0 observed CPU
model routes and0 unknown graphs within those accepted checks). Two mixed
ablations remained trace-unknown after3 attempts and were excluded; numerical
checks passed for both. Those exclusions are not NPU acceptance or CPU-fallback
proof. See [live-summary.json](live-summary.json).

Fresh30-block timing: unchanged baseline169.482µs, previous packed/league winner
164.522µs for two blocks. The same implementation won, so **additional league
speedup is0%** by construction. Packed vs unchanged baseline was2.93% in this
run; it is not a new optimization. No promotion occurred. The finite8-template
competition has not found a better implementation than the existing packed path.
The report/trace root is `/root/TPLMachine/reports/live-opening-league-20261108-v9`.

Reproduce with the two Playground CLI commands in its README and a fresh output
folder. Retained input artifacts are
`/root/TPLMachine/reports/mlp-egraph-20261108/measurements`; expert models are
`/root/TPLMachine/playground_models/pilot-20261108-v7`. Raw traces stay remote.
