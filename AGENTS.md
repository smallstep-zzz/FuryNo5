# FuryNo5 maintenance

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

For model optimization, large complete units are the default. Read
`docs/COARSE_GRAPH_COMPILATION.md`. Try the whole graph with official
SDK preprocessing first, reusing retained exact failures. Split only rejected
boundaries and keep complete branched blocks. The bounded eight-op merger is
not a substitute. Report compiler submissions, callable TCL roots, outer
Runnable calls and internal NPU Tasks separately. Read
`docs/YOLO11_WHOLE_COARSE_20261126.md` for the completed four-unit YOLO11 follow-up;
the older `docs/YOLO11_COARSE_20261126.md` is a partial historical trial.
Use current FHA source preflight and its exhaustive whole-model review ledger.
One faster block with unreviewed regions cannot complete whole-model optimization.
`coarse_compensated.py` is unqualified research code: its two-stage single-root
probe failed numerical validation and is not a default compiler route.
