# FuryNo5 maintenance

`FRAGMENTATION_REVIEW_REQUIRED` in a compiler/export return means 50 or more
producer fragments need review. Follow `docs/COARSE_GRAPH_COMPILATION.md#fragmentation-review`;
do not turn the warning into a violation, EDF-internal tiling claim or completed optimization.

For ATen → TCL → compiler → EDF / execution-plan repairs, start with:

```bash
python -m tplmachine.repair route PHASE --kind FAMILY
```

Phases: capture, binding, rule, compile, cache, numerical, runtime, package.
Read the starting procedure and the selected phase in `docs/REPAIR_GUIDE.md`.
Read only the owning rule/helpers and one retained failure; do not load whole
campaign logs. Reuse exact compile recipes before recapturing a model.

Fix common contracts, not model names. Preserve dtype/rounding, layout, ABI,
fixed numerical gates, cache integrity and strict NPU evidence. Keep pure rule
logic separate from subprocess/cache orchestration. Register compiler families
and their affected source dependencies in `tplmachine/compiler_registry.py`.

Use the guide's named-check plan and FHA's existing three-attempt journal.
Unknown checks remain unknown; an unexplained or unsafe change must be exposed
as an escalation. A stronger model receives the compact history and contract.
Local check success is not whole-model acceptance. No full build is required
for documentation/repair-tool changes; use their focused tests.

For model optimization, large complete units are the default. First read
`docs/COARSE_GRAPH_COMPILATION.md`. Try the existing whole-graph route and the
official SDK preprocessing before per-op lowering; split only actual rejected
boundaries. The bounded eight-op region merger is not a substitute for this task.
Report compiler submissions, outer runtime calls and internal NPU tasks separately.
Use the current FHA policy preflight and whole-model review ledger; a faster block
with unreviewed regions cannot complete a whole-model optimization request.
See `docs/YOLO11_WHOLE_COARSE_20261126.md` for the completed four-unit follow-up.

On a compiler host-memory guard/OOM or resource timeout, follow FHA's
`optimization-workflow.md#compiler-memory-and-repartitioning` immediately.
Split the failed region at complete semantic boundaries before repeating it with
more RAM/time. Preserve completed requests through exact source/ABI/SDK replay;
a prototype's four-part limit is not policy. Runtime HBM planning is separate.
An SDK `UnsupportedOpError` wrapping `memory explosion` follows the same bounded
route as a compiler-planning rejection; its index labels are not tensor shapes.
