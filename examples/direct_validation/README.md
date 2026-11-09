# Direct model verification on server5

These scripts are deployed to `/root/TCLMachine_test`. They need its existing
`.venv`, the editable TCLMachine source in `src/`, installed matching Furiosa SDK,
and the exact cached checkpoints/revisions listed in `run_model.py`. They do not
download models, edit model configuration or rename serialized artifacts as FXB.

```bash
cd /root/TCLMachine_test
.venv/bin/python run_model.py minilm --dtype float32 --out runs/manual-minilm
.venv/bin/python report.py
cat SUMMARY.md
```

New trial output directories must not exist. Keep `runs/`, `artifacts/`, compiler
logs and raw traces on the server, outside Git. Results include fixed numerical
tolerance, alternate input, ten repeated completed calls, transfer-inclusive warm
latency and official Task/CPU-route counts. Vision inputs are synthetic; short
text decode has no KV cache. A preparation failure has no inference timing.

`run_repair_cohort.py` prepares at most four models concurrently within its memory
budget, drains CPU compilers, then admits one NPU worker at a time. It waits for
external NPU-owner exit through pidfd events. `diagnose_features.py` compiles small
independent cases in CPU processes before serial NPU numerical/trace checks.
Feature scripts can exit zero while individual rows fail: read `summary.json`.
Likewise a completed cohort means trials finished, not all models passed.

Memory admission uses the larger of 12 GiB per worker or 125% of that model's
retained peak RSS, plus an 8 GiB cohort reserve. LFM2 planning reached 44.7 GiB
despite its much smaller weights, so weight size alone is unsafe. Unknown models
still use a heuristic floor; start small rather than treating this as a hard
proof against compiler-memory spikes.

See [the repair report](../../docs/DIRECT_REPAIR_STATUS.md) for accepted cases and
the first remaining blockers. No test runs against server25's external API.
