# Device-specific region portfolio

This is a separate Playground optimizer, not an ISA emulator, compiler scheduler,
production rewrite pass or automatic NPU support claim. It searches graph covers
using **the exact device and cost domain** supplied by a trusted cost book.

```text
Captured logical graph / typed region
  → canonical semantic subgraphs (not model names)
  → device-specific implementation/cost records
  → connected single-op and fused-region matches
  → bounded best-first cover + layout boundary costs + memory gate
  → reviewable proposal and validation requirements
  → existing compiler/numerical/trace/whole-graph acceptance gates
```

## What is implemented

- Canonical keys preserve topology, input reuse, tensor shape/dtype, operation
  attributes and precision/rounding. Renaming a model/node does not change its
  semantics. Layout is an explicit tactic/boundary condition, not a free cast.
- Connected regions may be single ATen-like operations, MLP, CNN, Attention,
  Pooling, Merge or another declared pure pattern. No family name gets a special
  always-fast implementation. Templates/semantics must be authored once and
  independently validated; the tool never declares two arbitrary ops equivalent.
- Device/target/SDK/compiler/precision fingerprints are exact. Hardware ns also
  requires hardware revision, driver, runtime and measurement protocol. RNGD cost
  records cannot be reused for Warboy or another SDK. Missing is unknown.
- One run uses official estimated cycles **or** admitted measured ns. It rejects
  mixed sources/units and positive costs without provenance. A static cost does
  not establish compilation, numerical correctness or NPU execution support.
- Pure dead branches are removed. State/mutation/alias-sensitive graphs are
  rejected instead of silently simplified. No BF16 algebraic reassociation.
- The search considers whole-region replacements and alternative boundaries.
  A locally faster kernel can lose because its layout adapter costs more. A
  compatible downstream tactic can instead make that pair preferable. Fan-out
  values are kept until their last consumer; escaping intermediate outputs cannot
  disappear inside a fusion.
- Unknown transfer costs block that combination. Workspace unknown + a hard
  memory limit blocks it as well. Peak memory is only a logical allocation
  estimate, not physical HBM or allocator proof. Prepacked static weights require
  an explicit precondition; their setup must be validated/timed separately.
- Best-first search with nonnegative costs is exact **within the enumerated,
  registered, serial-cost space** if it completes without truncation. Limits:
  128 pure static nodes; connected regions default6/max12 nodes; region budget
  default512; state budget default5000; queue bounded to4×state budget. Exhausted
  budgets are reported and cannot claim global optimality. A large model should
  first be represented as typed regions; unrestricted ATen graphs are not supported.
- Results expose selected sources, logical inputs/outputs, adapter IDs, source/
  evidence hashes, book/graph/proposal hashes and missing evidence. Logical
  operands are not necessarily the executable kernel ABI: the packed MLP adapter
  consumes3 kernel arguments derived from4 logical operands. Binding remains
  unvalidated until actual compilation/numerical/trace acceptance.

## Reproduce the real cost screen

With the installed SDK on the RNGD server:

```bash
python -m optimization_playground.device_sweep \
  --output /path/to/fresh-report \
  --cache /root/.cache/TCLMachine/device-portfolio --workers 4
```

No weights, HF download, original-model training, LLM calls or NPU execution are
needed. It expresses10 MLP shapes ×2 complete TCL implementations and reuses the
existing `CostEstimator`/official-tool cache. CPU-heavy cost collection respects
the common lock so it does not overlap our owned NPU timing window. Tool outputs
and priors remain distinctly labelled. Source/target/tool-equivalent requests reuse
cached estimates. The resulting `book.json` and `graph-*.json` feed the planner.

Metadata-only search also works without an SDK:

```bash
python -m optimization_playground.device_graph \
  --graph docs/validation/device-portfolio-20261108/graph-example.json \
  --book docs/validation/device-portfolio-20261108/book-example.json \
  --output /tmp/new-device-plan.json
```

Add `--memory-limit BYTES` only with known workspace records. The supplied static
book deliberately has unknown workspace and will fail a hard memory gate.
The CLI prints a compact summary; the JSON contains full matched steps/gaps.
A fresh output is mandatory. This command does not download, compile or execute.

To add an implementation: record its canonical `region_contract`, exact source,
input/output layouts, required adapters/preconditions, workspace evidence and a
same-domain device-scoped cost. The planner matches that record mechanically.
An official estimator failure is recorded as unknown, not silicon unsupported.
For a new device, collect/import its own costs and route-specific support evidence;
no Warboy adapter or performance data has been fabricated here.

## Current measured limits

See [results](../docs/validation/device-portfolio-20261108/RESULTS.md).
The current real cost book covers only RNGD MLPs. The family-independent solver is
unit-tested for CNN/MLP/Attention/Pooling/Merge, but these tests are synthetic logic
controls, not device support or performance measurements for the other families.
No automatic new CNN/Attention kernel generation or production graph rewriting is
included. When those implementations/costs are missing, report a small evidence
request to FHA; do not invoke an LLM for each already-covered numerical setting.

The serial proxy does not model concurrent overlap, resource contention, adapter
caching, host launch cost or measured end-to-end latency. An estimate-based best
plan is a shortlist, never a deployment decision. Compare against the unchanged
**whole compiler graph** when available, since summing isolated ATen costs can
miss compiler fusion. Keep estimates, actual measurements and physical rooflines
separate; the registered candidate ceiling is not the hardware's ceiling.

The portfolio/timing-cache principles are consistent with
[TensorRT's fusion and timing-cache workflow](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html)
and [TVM MetaSchedule's builder/runner/database separation](https://tvm.apache.org/docs/deep_dive/tensor_ir/tutorials/meta_schedule.html).
Those libraries and their published speedups are not used as RNGD results.
