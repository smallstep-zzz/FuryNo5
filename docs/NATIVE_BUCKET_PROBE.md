# Tiny native FXB bucket ablation

`tests/probe_native_bucket_selection.py` tests a narrow question: does the official
Qwen3-8B engine accept and execute a tiny request after one `first_tokenwise`
manifest bucket is removed? It does not replace native dispatch or establish the
runtime's private search algorithm.

The experiment uses only the existing Qwen3-8B-FP8 snapshot at revision
`7cf451930f6022204fcea071cfaeaf8aa22d570e`, the genuine
`/root/qwen3-8b-fp8.fxb`, and independently extracted EDFs under
`/root/FXBEX/reports/native-fxb-v1/native-source`. Model location is read from
`/root/TPLMachine/reports/native-fxb-v1/weights.json`. No downloads or compilation
are performed. The installed matching interpreter is
`/root/miniconda3/envs/furiosa02/bin/python`.

## Preparation and scheduling

Run preparation on the remote host after copying the script there:

```bash
/root/miniconda3/envs/furiosa02/bin/python probe_native_bucket_selection.py \
  --mode prepare --work-dir /root/TPLMachine/reports/native-bucket-NEW
```

Preparation imports no SDK and opens no NPU. The output directory must be new.
The baseline points at the original archive. Two new archives remove only the
`first_tokenwise` manifest entry for size 1024 or size 1; every original EDF
remains present with the same bytes. EDF SHA256 values are compared against the
extracted source while copying, and archive hashes are retained. Allow about
1.4 GB of additional disk space. The original archive and weights are never
rewritten.

Only the coordinator should run the next command once its exclusive NPU slot is
available. It runs three children sequentially, each with a 420-second bound,
and terminates only its own process group on timeout:

```bash
/root/miniconda3/envs/furiosa02/bin/python probe_native_bucket_selection.py \
  --mode run --work-dir /root/TPLMachine/reports/native-bucket-NEW \
  --devices npu:2 --timeout 420
```

`--case baseline`, `--case remove_unused_1024`, or
`--case remove_requested_1` runs one case for coordinator-controlled scheduling.
An already attempted case is not overwritten. Failure of the baseline stops the
three-case run. Each child uses the official `LLM` with an explicit FXB, a
512-token context cap, and one prompt forced to generate two tokens. HF offline
mode is set. Profile-guided decode batching is explicitly disabled to avoid a
startup cost-measurement sweep; this experiment therefore does not evaluate the
default profile-guided optimizer. CPU tokenization and default CPU sampling are
host work; this is not whole-model NPU-only acceptance.

Reparse existing results and raw traces without importing the SDK or opening a
device:

```bash
/root/miniconda3/envs/furiosa02/bin/python probe_native_bucket_selection.py \
  --mode summarize --work-dir /root/.cache/TCLMachine/native-bucket-20261108-v2
```

This writes the small `trace_replay_summary.json`, including result/trace hashes
and request-window counts, and refuses to overwrite an existing output. It does
not rerun generation or modify the retained inputs.

## Evidence and interpretation

The script enables the official profiler environment variables described in the
[Furiosa Python profiling example](https://forums.furiosa.ai/t/furiosa-llm/364),
then calls `LLM.shutdown()` to flush traces. It keeps per-case raw Chrome traces,
logs, optional public engine metrics, progress, outputs/errors, and compact
observation JSON. No SDK Python source or binaries are modified. The tutorial
predates the installed SDK, so actual trace production remains a measured gate.

Size 1 is a **hypothesis** for a single-request decode; size 1024 is a
**hypothesis** for an unused control. A removal can fail a loader completeness
check before the scheduler sees a request. A successful request after removal
can show that this manifest entry is not strictly necessary in this configuration;
it does not identify which replacement ran. A failed request establishes only its
recorded error and phase. Compare both ablations with the successful baseline.

`trace_summary(path, (generation_start_unix_ns, generation_end_unix_ns))` counts
tasks whose entire absolute span lies within the recorded generation call.
It requires `cat=NPU`, `ph=X`, positive duration and `cycle_actual`, an explicit
NPU `device_name`, and ordered `span_start_sec/nsec` and `span_end_sec/nsec`.
Missing or invalid device evidence is excluded; startup and spans crossing the
request boundary are excluded. No request window means no request task counts.

The installed SDK emits explicit `Tokenwise { input_size: N }` and
`Attention { batch_size: B, attention_size: A, kv_cache_size: K }` task names.
The parser requires agreement with their structured args (`input_size`,
`batch_size`, `attn_size`, `kv_cache_size`) before counting bucket sizes.
These are observed task bucket choices. `actual_first_tokenwise_bucket` and
`artifact_task_link` remain unknown because the trace does not identify the
exact `first_tokenwise` EDF file or its hash. An attention phase name alone
cannot establish that identity. Returned text or the inventory of loaded EDFs
is insufficient.

## Recorded three-case observation

The coordinator's completed run is retained durably at
`/root/TPLMachine/reports/native-bucket-20261108/`, with each case's
`.result.json` and `.trace.json`. Replaying these retained traces through the
request-window parser opens no NPU and performs no model execution.

| Manifest case | Observed tokenwise tasks inside generation | NPU tasks |
|---|---|---|
| Original baseline | size 1: 37; size 128: 37 | 146 |
| Remove first_tokenwise size 1024 | size 1: 37; size 128: 37 | 146 |
| Remove first_tokenwise size 1 | size 2: 37; size 128: 37 | 146 |

All three generations returned. Each request also recorded 36 attention tasks
at `(batch=1, attention=128, KV=0)` and 36 at
`(batch=1, attention=1024, KV=1023)`. All 146 tasks per case have positive device
execution evidence on `ClusterId(npu2pe0-3)` and lie within that case's generation
window; none were excluded for invalid device metadata or time-window mismatch.

Removing the size-1 manifest entry changed the observed tokenwise task bucket
from 1 to 2 while keeping the request executable. Removing size 1024 retained
the baseline task buckets. This supports adaptation to a remaining larger
tokenwise bucket for this workload and configuration. It does not establish the
private lookup data structure, which exact EDF each task used, a global fastest
choice, or the default profile-guided batching policy. These tiny profiled runs
are routing evidence, not a latency benchmark or numerical model acceptance.

Official `fxb.cache_add` / `fxb.check` compatible-versus-incompatible fingerprint
experiments test **artifact discovery and compatibility**. They are a separate
question from choosing a bucket inside an already loaded FXB; evidence from one
must not be used to claim the other's selection policy. No incompatible EDF ABI
or forged fingerprint is submitted to the NPU by this probe.

Offline script check:

```bash
python tests/probe_native_bucket_selection.py --mode self-check
```

This check runs full preparation on a tiny real ZIP, verifies both ablations,
retained member bytes and the original archive hash, and checks conservative
trace parsing. The EDF fixture bytes are synthetic; this is not NPU evidence.
Preparation and NPU outcomes must be recorded separately in the chosen evidence
directory. After a failed preparation, use a fresh directory; partial outputs
are retained for diagnosis and never overwritten.
