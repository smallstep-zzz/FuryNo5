# Small LayerNorm feature, research only

The compensated CPU reference matches retained cached fixtures. The existing
compensated FMA primitive executed on RNGD but failed adversarial inputs; this
does not qualify a general FMA or LayerNorm route. No production rule is registered.

`staged-handoff.json` records the first compiler failure, bounded preparation,
and the durable NPU follow-up. `probe_staged_layer_norm.py --phase prepare-cpu
--root STAGE_ROOT` prepares a typed partition from `tcl_stages.py`. The one-stage
official loader gate precedes the four-worker batch. `--phase after-prepare
--root STAGE_ROOT --wait-job PREPARE_JOB --fixtures FIXTURE_DIR` waits on the
existing job, verifies the retained native FXB and EDF hashes, then uses the
canonical device lease. It does not compile during replay or retry a failed
preparation. Do not launch a second copy of either live job.

The original 32-tactic preparation ended with seven `No producer` rejections;
its dependent run correctly skipped NPU. A minimal constant/bit-reinterpret
probe reproduced the rejection. `probe_layer_norm_frontier_repair.py` inserts
typed cuts only in those failed stages and authenticates all 65 retained stage
bindings. The refined 79-stage FXB executed on RNGD but failed numerical
acceptance. `frontier-repair-receipt.json` records both outcomes and hashes.

Use `python -m tplmachine.research.jobs status RUNTIME_JOB` for a one-time
snapshot, or `wait RUNTIME_JOB` for the completion event. Read the compact
`deferred-runtime.json` and `replay-summary.json` under the stage root. A
completed process or native format2 manifest is not numerical acceptance.
Require the replay's finite/zero/class and tolerance results, actual per-step
NPU Tasks, no CPU routes, and a new runtime load. Retain raw traces on the server.

The references are CPU computations outside the trace; no checkpoint or input
tensor payload is in Git. Keep the original output tolerance and exact/auxiliary
stat counts separately. A prior whole-model rejection of the unfused candidate
is still a blocker to automatic adoption; no whole model was run here.
