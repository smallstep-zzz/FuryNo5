# Whisper: singleton-axis stride admission

Whisper's BF16 matmul operands were contiguous, but their size-one axis strides
were not always canonical. The rank4/5 rule compared every stride literally,
incorrectly rejecting12 nodes. Singleton-axis strides cannot change addresses.
The shared rule now compares strides only on dimensions larger than one; rank,
dtype, positive shape, length, real strided dimensions and budgets remain guarded.
No model ID exception or implicit cast was added.

Server5 CPU regression:8 tests passed. Identical cached Whisper preflight:
48 unresolved nodes/25 groups ->36 nodes/24 groups,5.81s. This is admission,
not whole-model NPU execution. Mask preprocessing and other blockers remain.

The external noncanonical-stride probe still failed at the strict runtime input
ABI guard as expected; that guard was not relaxed. An initial internal probe
launched from stdin failed because multiprocessing spawn cannot import stdin.
Use the committed file-based reproduction instead:

```bash
python tests/hardware/probe_unit_stride.py --out /new/unit-stride-evidence
```

Raw attempts remain under `/root/fxbx_tclmachine_test/` on server5. See the
[validation JSON](validation/common-attention-20261110/unit-stride.json) for the final NPU/numerical outcome:
five calls passed, max absolute error0, three compute graphs/three confirmed
NPU graphs, zero unknown graphs and zero SDK CPU routes. No throughput
speedup is claimed from a metadata admission fix.
