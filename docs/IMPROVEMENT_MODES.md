# Improvement and runtime modes

These are explicit entry points, not an environment switch that silently changes
an application. Existing `tplmachine`/`tclmachine.optimize` callers keep their
behaviour. Importing the public package does not launch collection or training.

| Owner/mode | Work | Prohibited automatic action |
|---|---|---|
| TCLMachine improvement | Generate typed workloads, deduplicate tool observations, fit a bounded proposal, group issues | Kernel repair, SDK upgrade, deployment |
| TCLMachine runtime | Verify a frozen decision and load its exact prepared programs | Search, collection, fitting, acceptance from predicted costs |
| FHA | Repair a missing/incorrect kernel or its model integration using one minimal packet | Read the entire corpus, weaken precision/trace gates, duplicate an existing repair |
| FXBEX | Package/load a separately accepted model | Treat an estimate or issue-resolution note as model acceptance |

## Tool-first improvement

```bash
python -m tclmachine improve --config /path/to/model/config.json \
  --model org/model --data-root ~/.cache/TCLMachine/improvement \
  --workers 4 --train-surrogate -o reports/improvement/NEW

python -m tclmachine improvement-report \
  --data-root ~/.cache/TCLMachine/improvement -o reports/improvement/REPORT
```

The initial typed generator handles transformer linear shapes inferred from
positive dimensions in `config.json`. It opens **no weights**, downloads nothing,
and does not claim to have traced or ported the full model. Gates reject a
conservative parameter upper estimate above20B and unbounded row buckets. Actual
data are BF16 inputs, FP32 contraction accumulation and BF16 outputs, independently
of the original checkpoint's quantization. Other architectures require a separate
typed extractor; do not guess from a model name.

Four workers launch independent official compiler **processes**, avoiding Python
GIL limitations. A per-key lease prevents duplicate evaluations across concurrent
model collectors; short SQLite transactions serialize results. Work is keyed by TCL bytes,
target and the probed executable/version/help hash. Identical gate/up shapes share
one observation; model/role contexts are preserved. Reusing the same workspace
does not launch duplicate evaluations or inflate sample counts. Distinct workspaces
are intentionally independent. `no compilable tactic` from the estimator is an
estimator gap, **not evidence that EDF compilation or NPU execution is unsupported**.

Raw TCL/evaluator logs, SQLite and raw profile copies live in the data root. The
default is `~/.cache/TCLMachine/improvement`. New work stops at90% filesystem usage,
the2GiB reserve, or the logical data ceiling (1000GB under the home cache;100GB
elsewhere); no still-needed cache is deleted. Report directories and trained model
proposals remain durable outside the cache. Training payloads/binaries are ignored
by Git; only small checked summaries should be committed.

For a long run, use existing `research.jobs start JOB -- COMMAND` and
`research.jobs wait JOB`. A detached supervisor survives SSH disconnects; `wait`
uses kernel completion events. `research.jobs stop JOB` requests termination.
The new collection is bounded to4096 tasks and8 workers; it is not an unbounded
background service. CPU collection/training must finish before exclusive NPU
performance validation. Use the shared scheduler/lease for all device work.

## Three different data sources

| Source | Needs NPU? | Allowed use |
|---|---|---|
| `furiosa-tcc --evaluate-tcl` | No | Estimated cycles, cheap auxiliary prior/shortlisting |
| Rust `--dump-schedule` via existing capture/explicit mapping | No device execution, but compilation required | Static timeline features; known compatible Rust toolchain only |
| Torch/EDF profilers | **Yes, or reuse a retained profile** | Real execution evidence/cycles; not automatically exact-EDF labels |

Official documentation announces the evaluator in the
[2026.5 beta notes](https://developer.furiosa.ai/v2026.5.0b0/en/whatsnew/release-2026.5.0b0.html).
The installed server CLI advertises `tcc v2026.4.0 (b1baffa75)` and actually returns
integer costs for this option. We probe capabilities and preserve the binary hash
rather than infer availability from a release number. No SDK was upgraded.
The [official profiler tutorial](https://forums.furiosa.ai/t/furiosa-llm/364)
describes actual device-cycle measurement; it does not replace NPU execution with
simulation. EDF CSV and the general trace are collected in separate runs.

`official_tools.edf_csv` accepts the documented headered `device,name,cycle` form
and the **observed2026.4 headerless** `ClusterId(...),name,cycle` form. Unknown
schemas fail explicitly. Mixed layers/requests with the same task name remain
individual raw observations. Their mean/sum is not a single EDF's latency; exact
EDF identity and selector-label eligibility remain unknown/false. Raw observations
are content-addressed under `profiles/`, with context in a separate SQLite table.

Compiler estimates train only a separately named optional XGBoost surrogate whose
target is `compiler_estimated_cycles`. It first smoke-fits, saves and reloads a
tiny model, then runs a bounded fit and validates on disjoint `(K,N)` shape groups.
It neither calls the hardware-only trainer with fake labels nor weakens
`evidence.admit`. A worse proposal keeps the baseline and creates one structural
issue. Even a better proxy proposal does not activate a production model.

### Official-first cost API with learned fallback

```python
from tclmachine import CostEstimator

cost = CostEstimator().evaluate("kernel.tc", shape=[1, 1024, 1024],
                                operator="aten.mm.default", dtype="bfloat16")
print(cost["estimated_cycles"], cost["value_origin"])
```

`value_origin` is `official_estimator`, `learned_surrogate`, or `unknown`.
The official positive finite cycle value passes through unchanged. Only when it
cannot return a value does the API try our registered, validated compiler-cost
surrogate. Compiler/target scope, BF16 mm M,K,N contract and model hash must match;
without a compatible prior the result is explicitly unknown, never zero.
The fallback includes model version, validation error and the official failure.
It is a cycle estimate, not measured NPU time or proof of correct execution.

`improve` also writes this view to `costs.json`. Raw tool failures remain failures
in the database, and predicted values never become training labels. A better
compiler surrogate may be registered for cost fallback, while deployment/runtime
acceptance still requires the unchanged hardware evidence gates. Durable priors
live under `~/.local/share/tclmachine/compiler-priors`, configurable with
`TCLMACHINE_PRIOR_REGISTRY`; training artifacts never belong in the bulk-data cache.

More repeated observations are not more independent workloads. One architecture
with four shape groups cannot establish multi-architecture generalization. Prefer
the directly available official estimator to a surrogate that fails validation;
add independently varied contracts before spending more training time.

## Runtime: consume a frozen accepted choice

```python
import tclmachine

with tclmachine.load_plan("decision.json", "prepare.json", "environment.json") as model:
    y = model(*prepared_npu_tensors)
```

The input ABI is the exact prepared shape/dtype/stride, including static weight
packing. This loads a region/DAG, not arbitrary model names or weights. A full
model adapter and whole-model acceptance remain necessary. `load_plan` delegates
to the already tested hash-bound loader, does not call a trainer/estimator, and
does not accept compiler-surrogate proposals as deployment decisions. SDK, files,
logical binding and environment gates remain unchanged.

## Deduplicated reports and FHA boundary

`issues.json` returns only counts and the top20 groups; `issue_index.json` is the
full mechanical index. Each group has a stable ID, occurrence count, cause, owner,
and up to three representative records. Identical re-imports do not increase
counts. Shape/dtype/source/reproduction details stay attached; one shared cause
does not imply every shape is fixed.

Compiler, numerical, NPU-execution and CPU-fallback failures go to **FHA**.
Estimator limitations, profiling schema gaps, missing evidence, storage and
surrogate-generalization problems stay with **TCLMachine**. Import structured
worker failures without an LLM:

```bash
python -m tclmachine improvement-report --data-root ~/.cache/TCLMachine/improvement \
  --failures small-failures.json -o reports/improvement/FAILURES
```

Each input needs `stage`, `message`, `context` and `sample_key`; retain `operator`,
`dtype`, `environment`, `tool_scope`, `reproduce` when known. The resulting
`tclmachine.repair-packet.v1` is an owner-routed **handoff**, not an agent launch.
TCLMachine does not invoke Codex SDK or change TCL on its own. FHA should load one
packet, reproduce it, match existing rules, and request only that kernel's missing
implementation. See FHA's `references/tclmachine-feedback.md` for the bounded flow.

## Direct checks and unattended multi-model campaigns

FHA may invoke TCLMachine directly for a known reproducer or focused rule fix.
hf-librarian is used for category intake, many models and training automation,
not as a mandatory intermediary. Its detached controller runs CPU worker
processes at2 →3 after2 successes →5 after5 successes, constrained by effective
memory. All NPU probes share the existing FXBEX canonical lease; feedback and
training use a second shared lease. Queue/admission waits are recorded separately
and excluded from active execution time. Concurrent CPU work is permitted here
because these correctness probes produce no hardware performance labels.

The controller pins configuration revisions, records per-model coverage and
merged validation scores, and survives SSH disconnection. FHA returns after
launch readiness; it queries status once only when the user asks. Failures are
grouped before a focused repair, with at most3 reason/change/validation attempts.
The `research.campaign_worker` collect/execute/train/record phases are independently
callable. They test configuration-derived initialized projections, not downloaded
model weights or whole-model quality. See hf-librarian's campaign README for plans.

## Reproducible one-model check

`tests/validate_improvement_mode.py` runs the estimator corpus and tiny fit, then
one independently compiled model-derived mm audit and a separate three-prompt
native EDF-profiler run. It uses existing pinned Qwen3-8B assets and no downloads.
It emits JSON and continues profile postprocessing from retained receipts after
an adapter failure; it does not repeat successful NPU work.

```bash
python tests/validate_improvement_mode.py \
  --weights-record /root/TPLMachine/reports/native-fxb-v1/weights.json \
  --fxb /root/qwen3-8b-fp8.fxb \
  --data-root /root/.cache/TCLMachine/improvement-v1 \
  --output /root/TPLMachine/reports/improvement-NEW
```

The native child uses the matching installed `--native-python`; use a compatible
FXBEX scheduler-lease adapter on `PYTHONPATH`. This explicit test uses the NPU;
ordinary `improve` does not. Read the compact
[validated result](validation/improvement-20261108/RESULTS.md), not raw traces.

## Official graph decomposition before new TCL

`from tclmachine import inference_decompositions` returns the installed PyTorch
standard inference decompositions plus the validated flatten/index_select embedding
lookup. Use it explicitly with `ExportedProgram.run_decompositions(...)` and the
public Furiosa compiler. It does not silently change `tclmachine.optimize`, install
an ATen override or claim all graphs are supported. FHA owns model-specific input
packing and numerical/trace/independent-package acceptance. The common rules live
in TCLMachine rather than being copied for every model.

`bind_exported` resolves nonpersistent BUFFER inputs from the public `constants`
map; persistent parameters/buffers still require `state_dict`. Missing mappings,
mutations and unknown constants remain errors. The BERT integration verified
whole-model NPU execution at batch1/sequence16/BF16 and a standalone FXBEX reload.

Campaign collection accepts bounded `--rows` values (1..4096). The representative
NPU probe uses the minimum requested row size, and retains memory/trace/numerical
gates. The former m=1-only admission constraint was removed after an actual
[3,128,128] probe passed with zero numerical mismatches and official NPU trace.
The hf-librarian continuous manager can fill new row contracts, merge earlier
teacher indexes and refit only when unique teacher keys change. Its CPU-overlapped
NPU checks are correctness evidence, not isolated hardware performance labels.
