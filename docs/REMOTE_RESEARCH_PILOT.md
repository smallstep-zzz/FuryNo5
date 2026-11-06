# Remote short-first research campaign

All model inference, trace collection and predictor fitting run on the RNGD host in
`/root/TPLMachine`. The laptop is only a source editor and launcher. These are cost
predictor experiments, not model-weight training or whole-model acceptance tests.

## Durable execution

Use the SDK-compatible Python interpreter (the pilot uses the isolated host venv
`/root/.cache/tpl-campaign-host-env/bin/python`). Run from a frozen source snapshot.
`python -m tplmachine.research.jobs start JOB -- COMMAND...` creates a detached
supervisor and child session with file logs. A readiness pipe acknowledges startup.
`python -m tplmachine.research.jobs wait JOB` waits for a Linux pidfd completion
event, not repeated status queries. `jobs stop JOB` validates supervisor identity
before signalling. `result.json` is the completion receipt. Restarting collection
reuses intact accepted evidence and retains exact failures instead of blind retries.

`research.followup COLLECTION CORPUS OUTPUT` waits on the collection job's completion,
checks evidence, fits short M0/M1/M2/M3 models and a bootstrap ensemble, reloads every
model in a fresh process, then seals predictions before measuring held-out model
contracts. Any failed gate writes a compact failure receipt; long training is not
automatically started. This is safe to leave running through an SSH disconnection.

## Resources and retention

CPU reservation is 90% of effective affinity, with up to four independent compiler
processes. In the current 16-core container, two compiler processes use six compiler
threads plus one Torch thread each (14 total). Small learner fits retain an eight
thread budget after collection; simultaneous training is not needed for the 0.22 s
pilot. Prepared queue: four artifacts, 512 MiB; stop below 1 GiB free disk. Memory
admission also checks container and host headroom. Actual NPU measurement uses the
shared exclusive device lease. Compiler preparation drains before latency measurement
to avoid treating CPU contention as kernel cost. Only our background extraction
process may be suspended, with an independent resume guardian.

Private fixtures, original observations, failure reproducers, raw official traces,
source snapshots and predictor checkpoints stay under `data/` and are Git-ignored.
After model inference fixtures are exported and model references closed, targeted
`hf cache rm model/OWNER/REPO --yes` removes downloaded weights, not training data
or credentials. No PyPI or Hugging Face publication is performed by this campaign.

## Evidence and limitations

Measurements require official task trace coverage, numerical checks, completion,
seven timing blocks, immutable file hashes and matching observed environment.
CPU sample duration and NPU lease occupancy are separate. Compiled objects, device
residency and utilization alone do not establish NPU execution. Test labels never
enter predictor fitting. Duplicate canonical contracts are marked as reuse, not
novel-model generalization. Bootstrap disagreement is not a calibrated confidence
interval. A graph-structure GNN is deliberately gated on sufficient graph data.

The initial corpus has twelve frozen model assignments; `prajjwal1/bert-tiny`
failed its unmodified config loader, leaving eleven successfully extracted models.
This deficit is retained as a failure rather than disguised as six successful
training models. Full-model deployment, FXBEX packaging and a speedup claim require
separate complete-pipeline validation; isolated contract results cannot substitute.

## Crash containment and CPU allocation

The guarded runner supervises a fresh process for each compiler job and each NPU
batch, using pidfd completion events and deadlines. A native compiler crash cannot
poison a shared Python process pool. Compiler supervisors use threads only to wait
on actual independent compiler processes. CPU budget is 90% of the **effective CPU
affinity**, not the host core count. On the current server the container exposes
16 of 128 host cores, so the effective budget is 14 cores. Enlarging the container
cpuset is an infrastructure change; adding Python threads cannot bypass it.

Every process has `.running.json`, `.exit.json` and a bounded log excerpt on failure.
NPU failures additionally append `worker_failures.jsonl`. Failed multi-artifact
batches are split to isolate a culprit; only a single isolated failure is attributed
to a candidate and quarantined in its `failure.json`. No failed run is training data.
The parent retains the shared NPU lease through exit, SMI liveness and stale-process
mapping checks, and isolation retries. Failed health checks halt the queue; no
reset/reboot or automatic unbounded retries. Eight consecutive worker failures trip
a circuit breaker. The next successful test still needs official NPU trace evidence;
a healthy SMI status is only permission to admit the next test.

A SIGSEGV injection on the remote host confirmed crash logging, process reaping and
successful execution of a following independent test. This injection is a host
supervisor test, not an NPU kernel crash experiment. The original follow-up exposed
public compiler-cache deserialization panics; its own process group was stopped,
with predictors and all data retained, before guarded real-NPU tests were admitted.

The current container also has an **80 GiB memory limit**, independently of host
RAM. Admission uses the smaller of MemAvailable and `memory.max - memory.current`,
reserves 10% (at least 1 GiB), and budgets 2 GiB per isolated compiler process.
This estimate is a conservative admission heuristic, not a guarantee against a
compiler's unexpected peak; OOM/native exits are still recorded and quarantined.
Small pilot XGBoost fitting took 0.22 seconds, so parallelizing those particular
fits would add scheduling complexity without a measured gain. Larger independent
fits may share the same CPU/memory reservation; they must not overlap timed NPU
performance windows. Two 6-thread compiler workers plus one Torch thread each fit
the current 14-core budget. This is parallel **process** execution, not threaded
Python compilation.

## 30 GB private-data budget and preprocessing

All campaigns share a 30,000,000,000 byte logical-file budget under
`/root/TPLMachine/data` (`TPL_DATA_ROOT`). Symlinks are not followed or double-counted.
Before each collection window and fixture write, admission includes projected new
bytes and a 2 GiB reserve for in-flight artifacts/logs. Full-model export checks
three copies of state before saving. Near the limit, stop new work; never remove raw
training evidence automatically. Core dumps are disabled for compiler/NPU children
to prevent a native crash from creating a multi-gigabyte dump. This is conservative
application admission, not an operating-system filesystem quota.

Preprocessing excludes failed trace/hash/environment/numerical/completion gates,
canonical train/validation overlap, exact artifact + input + environment duplicates,
and timing groups whose median absolute deviation exceeds 20% of the median.
Excluded measurements remain on disk with machine-readable reasons in the dataset
index. No filtering uses which candidate is faster, test-set labels, or model IDs.
The index records filter policy and retained raw-data hashes for reproducibility.

## Repeat timing and disconnected evening work

Timing inputs and program state are resident before the measured window. Separate
official profiling verifies coverage and correctness; it is disabled for latency
samples. After warmup and pilot calibration, seven blocks execute 1–128 repeats
with public stream synchronization. Every block begins after draining prior work.
The primary label is now the arithmetic mean of equal-repeat block averages;
median, standard deviation, repeat count and total execution count are retained.
This is completed host-dispatch-to-resident-output latency, including dispatch and
completion overhead, **not** a claim of profiler-derived pure device kernel time.
Compile, load, H2D, warmup, profiling, D2H and final cleanup are outside the interval.

`research.until CORPUS OUTPUT --deadline UNIX --after-job JOB` waits for the previous
job's kernel completion event, gathers unique train/validation contracts within the
remaining deadline, filters the dataset and performs a short fit/reload if budget
remains. Final-test contracts do not enter fitting. The Nov 6 evening campaign is
bounded by 21:00 Asia/Seoul (12:00 UTC). CPU compilation and timed NPU work deliberately
use separate windows; keeping both busy simultaneously would corrupt latency labels.
An exhausted useful queue, data cap, unsafe device or circuit breaker stops work
rather than fabricating useful work by repeating already accepted tests.
