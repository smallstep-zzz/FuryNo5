# ATen rule planning and opt-in PyTorch dispatch

The new `tclmachine.optimize(model, example_inputs=(...), target='furiosa:0')`
convenience API delegates to this explicit preparation; legacy `tplmachine` imports
are retained. Only `fallback='error'` is accepted. This is not implicit acceleration
of every model moved to the device.

The supplied `/Users/dong-jin/Downloads/aten2tcl_rule_converter` prototype was
reviewed as source, without installing it or executing its CLI/model loader.
Its useful contribution is a finite shape/dtype/layout rule registry, per-node
candidate source and structured support gaps. TCLMachine implements these ideas
in `tplmachine.aten`, using the public `tcl.Tensor` and `contract(to=...)` API
already used by this project's public TCL implementation. The supplied prototype
uses a different `Axis`/`out=` template; that syntax was not assumed compatible.

The prototype's SDK-check bridge imports Python identified by a plan. That is
arbitrary Python execution even with a directory traversal check. TCLMachine does
not load Python from plans, import external model files, or install that package.
`write_plan` creates JSON exclusively and never overwrites an existing file.
Candidate source is data; planning never imports the SDK or computes an operator.

```python
from tplmachine.aten import analyze_exported, write_plan

plan = analyze_exported(exported_program)
write_plan(exported_program, "new-plan.json")
```

Candidate rules cover positive static contiguous BF16 `aten.mm.default`,
`aten.bmm.default`, 2D or equal-batch 3D `aten.matmul.default`, and 2D/3D
`aten.linear.default`. Linear bias is added to the contraction accumulator before
the final BF16 cast, preserving the existing fused bias rounding contract.
Broadcasting, mutation, other dtypes/layouts and unknown operators produce
structured gaps. Generated source does not establish SDK support, numerical
accuracy or NPU execution.

The executable adapter is narrower: exact `aten.mm.default` and static 2D biased
`aten.linear.default` graphs are prepared. Linear reuses the existing verified
`research.tcl_linear.linear_bias` kernel, retaining FP32 accumulation through bias
addition and casting once at the end. Preparation exports a public `TclModule`,
compiles through the official SDK, creates a `Runnable`, and binds it to a unique
`tclmachine::mm_*` or `tclmachine::linear_*` operator
using public `torch.library.Library` definitions and PrivateUse1 implementations.
Existing ATen/SDK handlers and the global PrivateUse1 fallback are never replaced.
Repeated identical contracts within one graph share one prepared executable.

```python
import torch
from tplmachine.aten_runtime import prepare_model

class MM(torch.nn.Module):
    def forward(self, a, b):
        return torch.mm(a, b)

a = torch.randn(4, 8, dtype=torch.bfloat16)
b = torch.randn(8, 6, dtype=torch.bfloat16)
with prepare_model(MM(), (a, b), device="furiosa:0") as prepared:
    # Input transport is explicit. Inference performs no compilation.
    actual = prepared(a.to("furiosa:0"), b.to("furiosa:0"))
    # Collect official runtime traces and compare actual.cpu() to torch.mm(a,b).
```

The matching Furiosa SDK/driver is required. Preparation explicitly disables
SDK CPU fallback and selects fusion 8 / Single mesh before kernel construction.
No dependency is installed or upgraded. Inputs must match the prepared shape,
dtype, stride and device exactly, and must not require gradients.
Registered frozen parameters and buffers are copied
to the selected device once during preparation; trainable bound state is rejected.
3D and biasless linear remain candidate-only, with explicit runtime gaps. Normal export
guards remain active; PyTorch 2.10's exact `GuardsFn` type is classified as
host metadata validation. Arbitrary `call_module` nodes are rejected.
Before copying bound state, models above 64 MiB require known host memory
headroom for three times the unique tensor state size beyond the existing
watchdog reserve. Unknown or insufficient headroom fails with `MEMORY_BUDGET`.

There is no CPU kernel by default. `allow_cpu_reference=True` explicitly registers
a CPU oracle for development tests; it is not selected for NPU tensor dispatch.
Prepared reports leave execution and numerical acceptance `not_run`: official
per-graph trace evidence and independent comparisons are still required. Call
`close()` or use the context manager to release this graph's dispatcher libraries
and executable references. Other prepared graphs retain their registrations.

CPU checks (no hardware evidence):

```bash
python3 -m unittest discover -s tests -p test_aten.py -v
```

Guard compatibility was checked against the installed SDK environment and the
[PyTorch 2.10 export implementation](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/export/_unlift.py).
The preparation adapter is not a full model compiler, universal operator backend,
or standalone serialized deployment format.

## Isolated RNGD probe, 2026-11-07

The coordinator ran the adapter on the existing SDK/device environment with
BF16 inputs `(4, 8) @ (8, 6)`. The exported mm was rewritten to the unique
`tclmachine::mm_*` PrivateUse1 implementation, and its output passed the independent
CPU mm comparison at fixed `atol=0.02, rtol=0.02`. The official profiler recorded
two NPU task events for one compile UID, zero CPU execution routes and zero unknown
graphs. Ten repeated calls required no forward-time compilation.

The probe report is retained on that execution host at
`/root/TPLMachine/reports/aten-native-v1/result.json`. Warm host timings were
approximately 96–168 microseconds; these are uncalibrated observations for this
tiny shape, with no baseline comparison or speedup claim. This validates one
prepared operator graph, not the other candidate rules or a full pretrained model.
The probe preceded the final static assertion normalization, device-string
validation and preparation-failure cleanup changes; final source acceptance is
tracked separately by the coordinator's subsequent regression run.
