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

CPU compile processes: two, each with up to 24 compiler threads. Learner: eight
threads after collection. Combined reservations stay below the authorized 80 cores;
80 is a ceiling, not a requirement to saturate cores with duplicate work. Prepared
queue: four artifacts, 512 MiB; stop below 1 GiB free disk. Actual NPU measurement
uses the shared exclusive device lease. Compile preparation drains before latency
measurement to avoid treating CPU contention as kernel cost. Only our background
extraction process may be suspended, with an independent resume guardian.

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
