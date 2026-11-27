# FuryNo5 maintenance

`FRAGMENTATION_REVIEW_REQUIRED` in a compiler/export return means 50 or more
producer fragments need review. Follow `docs/COARSE_GRAPH_COMPILATION.md#fragmentation-review`;
do not turn the warning into a violation, EDF-internal tiling claim or completed optimization.

For a user's current FXBX Inspector selection, use
`tplmachine.inspector.client.InspectorClient().current()` or
`inspect_point("SERVER.p_REFERENCE")` for a user-pinned target. The client discovers
the read-only cross-server gateway at `http://127.0.0.1:8879` on connected NPU
hosts; the user's local controller is `http://127.0.0.1:8877`. A remote host's own
8877 only describes that host. See `docs/FXBX_INSPECTOR_COLLABORATION.md`.
The compact context records the package identity,
component/entry/step, current tab, retained ATen/EDF/TCL mapping and measurement
job IDs. Read `docs/FXBX_INSPECTOR.md`; do not guess missing mappings from images.
The default context is compact. Retain `rev`, request `?since=REV` for changes,
and fetch only required `/api/context/detail?kind=...&rev=REV` evidence. Never
attach the full graph, all TCL or raw profiler samples by default.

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

For model optimization, large complete units are the default.
`tests/hardware/build_coarse_bundle.py` starts at one whole unit when `--parts`
is omitted, then replaces only a failed leaf with two complete semantic children.
Explicit `--parts` is a fixed diagnostic override, not proof of this history.
Record its binary journal; any explicit split-budget stop leaves optimization pending.
Do not impose a fixed partition count on mechanical bisection; code repairs keep
the existing bounded repair journal and frozen numerical gates.
Read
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

`coarse_compensated.py` remains unqualified research code; its two-stage single-root probe failed numerical validation and is not a default compiler route.
