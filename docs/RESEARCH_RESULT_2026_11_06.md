# 2026-11-06 research checkpoint — no further training

The detached mean-latency campaign completed through the SSH outage. It collected
496 accepted measurements and 168 failures. Training used 420 rows / 177 canonical
queries from five models. Validation used 66 rows / 35 queries, all from DistilBERT;
this is insufficient evidence for generalization across all model families. M0–M3
saved and passed fresh-process reload. No test labels were used for fitting.

| Predictor | Validation mean top-1 regret | Latency MAPE |
|---|---:|---:|
| M0 analytical baseline | 1.49% | 74.97% |
| M1 richer analytical | 1.49% | 74.97% |
| M2 boosted latency | 2.81% | 19.83% |
| M3 pairwise ranker | 1.49% | not a latency predictor |

M0 remains the default candidate selector. M2 is retained for duration estimates;
its lower timing error is not a candidate-selection or end-to-end speedup claim.
Snapshots now name ranking and latency roles separately. `predict(..., role='latency')`
uses the latency choice, while legacy snapshots and default calls retain old behavior.
Analytical prediction no longer unnecessarily imports XGBoost.

Refitting the same accepted data with this metadata separation took 1.77 seconds
and again selected M0 / M2. Additional held-out contract checks completed ten
Electra measurements and one ResNet-34 measurement before the user requested that
work stop without a demonstrated additional training benefit. The pending VAE check
was stopped; no full-model deployment or cross-family improvement is established.
All private data/checkpoints remain on the remote server under the 30 GB budget.
Do not start additional collection/training automatically from this checkpoint.

A later explicit user request authorized a **new collection-only** campaign, with
100 GB shared storage and an end time of Nov 7 10:00 KST. This does not revoke the
no-further-training decision above. See `DIVERSE_COLLECTION_RUNBOOK.md`; the prior
checkpoints and measurements remain unchanged.
