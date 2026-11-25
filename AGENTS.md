# FuryNo5 maintenance

For a user's current FXBX Inspector selection, read the serving host's
`http://127.0.0.1:8877/api/context.txt` or use
`python -m tplmachine.inspector.agent context`. It records the package identity,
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
