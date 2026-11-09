# Native execution owner — 0.5.0 source

TCLMachine owns inference capture, public normalization, weight binding, region
selection, genuine EDF compilation and the declarative tensor execution plan.
fxbX0.8.0 owns transport, validation and loading. The projects remain separate;
loading does not require TCLMachine or a compiler.

No model ID, architecture name or Python class selects a rule. Those fields are
provenance. Rules use ATen semantics, static shape/dtype/layout and explicit state.
Missing support needs a reusable rule, never a model exception/config rename.

```python
import torch
from tclmachine import export_model
from fxbx import GraphFXB
model = torch.nn.Sequential(torch.nn.Linear(8,12), torch.nn.ReLU(),
                            torch.nn.Linear(12,8)).bfloat16().eval().requires_grad_(False)
x = torch.randn(4,8,dtype=torch.bfloat16)
export_model(model,(x,),'./example.fxb',compile_workers=4)
with GraphFXB('./example.fxb',weights=model.state_dict()) as runtime:
    outputs = runtime.predict((x,))
```

Public TCL/`furiosa-tcc` generate real EDFs. fxbX writes a native v2 manifest and
executes the explicit plan. This does not register an arbitrary model or chat/KV
scheduler in Furiosa-LLM. Weights remain external. Retained EDFs live under
`TCLMACHINE_ARTIFACT_ROOT`, default `~/.local/share/tclmachine/artifacts`.
Repeated typed regions share a hash-verified kernel cache scoped by SDK/compiler
and producer sources. Parallel workers receive metadata, not checkpoint copies.

Inference capture uses `no_grad` and narrowly needed `run_decompositions({})` to
inline grad wrappers and functionalize local copies. Actual input/buffer mutation
remains explicit and rejected. Unknown attributes are not erased. Default global
decomposition, weight/config/training-flag changes and CPU fallback are not enabled.

For a cell returning `(visible,next_state)`, pass `state_inputs={1:'slot'}` and
`state_updates={'slot':1}`. Zero-initialized state stays on NPU, state-only outputs
are hidden from default CPU results, and `runtime.reset()` resets it. Geometry is
fixed. This primitive is not dynamic KV paging or full-context validation.

Qualified rules cover BF16 2D/3D contractions, same-shape add/ReLU, closed
linear+ReLU and explicit int32 lookup boundaries. Unsupported regions are grouped
with source locations in `OUTPUT.fxb.plan/preflight.json` before compilation.
No rule does not mean SDK/NPU unsupported. Capture, preflight, parallel compilation
and packaging durations are separate in the result JSON.

`FXBX_TRACE_STEPS=1` adds propagated official per-step profile spans. Acceptance
requires a matching NPU Task for every step, CPU numerical agreement, changed
inputs, repeats, state/reset and compiler-free fresh reload. See fxbX's
`docs/EXECUTION_PLAN.md` and small retained result JSONs for the measured scope.
