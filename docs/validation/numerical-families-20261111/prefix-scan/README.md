The resident integer FP64 scan matches CPU `cumsum` for the tested dense
FP32 `[1, 16, 1, 64]` input and last axis. It remains an unregistered
candidate: the current composition uses 898 dispatches and takes 56.29 ms
per warm call at the median. These are feature measurements, not model timing.

The installed Torch 2.10 CPU loop adds left to right in FP64 and rounds each
prefix to FP32. [CPU loop](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cpu/ReduceOpsKernel.cpp#L73-L87)
and [accumulator types](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/AccumulateType.h#L140-L147)
pin that contract. Native TCL scan and its F64-fetch variant pass ordinary
random inputs at `atol=2e-6, rtol=3e-5`, but lose `1` in cancellation and
return NaN after finite overflow should recover. See [the tolerance receipt](native-error-summary.json).

The integer candidate stores the 53 significant bits with guard, round and
sticky bits in two bounded I32 limbs. Each add rounds the private FP64 state;
each output rounds to FP32. The state layout is `[5, rows]`, ordered as high
limb, low limb, exponent, sign, and special-value class. Full64 creates it
on device from an inputless zero preparation and carries it between steps.
Only the final output, diagnostic state and final index leave the device.

| Scope | Verification | Official Tasks | CPU routes |
|---|---|---:|---:|
| [Stateful add](stateful-add-summary.json) | Six generated valid-state cases, two fresh loads; prefix and state exact | 288 | 0 |
| [Full64](full64-run-summary.json) | Fourteen generated inputs, two fresh loads; every prefix, final state and index exact | 50,288 | 0 |

Full64 reuses all 12 add EDFs byte for byte. The only new compiles are the
zero preparation, input packing, repeated gather/index advance, six binary
concat sizes, and output layout. One preparation step is excluded from the
897 compute steps. The six unprofiled warm calls range from 55.87 to 67.25 ms,
including input and final output transfers. [Source authentication](source-authentication.json)
records the matching source and consumer hashes.

To reproduce, use the matching producer checkout and f4025ef consumer with
SDK 2026.4.0 and Torch 2.10.0+cpu. Use new output directories. The stateful
compile runs up to four workers with two Rayon threads each and checks a
40 GiB raw host/cgroup headroom floor. Keep its retained EDFs for the full64
prepare phase.

```sh
export PYTHONPATH="$PWD:/root/fxbX"
export RAYON_NUM_THREADS=2
PREFIX_SCAN_PY=/root/TCLMachine_test/.venv/bin/python
PREFIX_SCAN_ADD=/tmp/prefix-scan-add-new
PREFIX_SCAN_FULL=/tmp/prefix-scan-full64-new

"$PREFIX_SCAN_PY" -m tests.hardware.probe_prefix_scan_stages \
  --phase prepare --out "$PREFIX_SCAN_ADD"
```

Run only in the coordinated exclusive NPU window. This wrapper holds the
canonical lease across both fresh loads and lets GraphFXB adopt that lease.

```sh
prefix_scan_run() {
  "$PREFIX_SCAN_PY" - "$1" "$2" <<'PY'
import os, runpy, sys
from tplmachine.research.npu_lease import npu_lease

module, output = sys.argv[1:]
with npu_lease() as admission:
    os.environ['FXBEX_NPU_LOCK_FD'] = str(admission['fd'])
    sys.argv = [module, '--phase', 'run', '--out', output]
    runpy.run_module(module, run_name='__main__')
PY
}

prefix_scan_run tests.hardware.probe_prefix_scan_stages "$PREFIX_SCAN_ADD"

"$PREFIX_SCAN_PY" -m tests.hardware.probe_prefix_scan_full \
  --phase prepare --add-plan "$PREFIX_SCAN_ADD/model.plan.json" \
  --out "$PREFIX_SCAN_FULL"

prefix_scan_run tests.hardware.probe_prefix_scan_full "$PREFIX_SCAN_FULL"
```

Expect `compiled_packaged_not_executed` from each prepare and `passed_exact`
from each run. Runtime compilation is guarded and CPU fallback is disabled.
Finite outputs and signed zeros match by bits; NaNs match by class. The
receipts cover these synthetic features only. Raw tensors, traces and EDFs
remain on the test host.
