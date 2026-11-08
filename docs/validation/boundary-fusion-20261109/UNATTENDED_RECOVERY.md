# Unattended recovery — 2026-11-09

The manager was alive in `waiting_for_new_catalog_or_rules` after wave111:
228 completed feature audits and20 failures since wave55. It exhausted admitted
unique row contracts, rather than crashing. A separate real bug prevented cumulative
training: the generated merged sample_index.json exceeded the strict16MiB input limit.
The previous successfully registered model stayed active; failed fits were not promoted.

Fix: generated large sample indexes use bounded shards, read individually through
the same strict JSON reader. Small indexes retain their list format. Regression tests
cover exact roundtrip and shard path confinement. No global input limit increase.
A failed training attempt gets a new preserved receipt when trainer code changes;
unchanged failed receipts are not retried indefinitely. No observations are deleted.

Added untested row families19,23,29,31 with the existing nine geometric buckets,
maximum4096 rows, to extend coverage. The worker-code fingerprint change first revalidates old feature
audits, reusing their compiler-cost cache; new row families follow. Existing
parameter limits, serialized NPU admission, data/disk budgets and event waiting remain.
The manager was paused at wave111 then resumed with the repair. These are initialized
configuration-derived feature audits, not full checkpoint/model acceptance tests.

Recovery confirmed: cumulative training passed with8,817 unique samples and a
proposal better than constant was registered for improvement. The manager advanced
to wave114. Serving/hardware-latency predictor promotion remains disabled.
