# Fixed causal attention masks in FXB plans

The SDXL CLIP capture builds a Boolean keep mask using a comparison of
static token positions. The planner now recognizes the exact upper-left
triangle from bounded CPU compile-time values. The proof excludes runtime
inputs and buffer-derived masks. The lowered graph adds an FP32 bias of
positive zero and negative infinity before the existing safe softmax.
The FXB consumer needs its existing zero-input EDF capability.

The inputless TCL bias shares the integer triangle generator used by the
padding mask rule. It has no Boolean tensor ABI. Uses of the same mask
within one capture share the bias. The compiler cache fingerprints both
the generator and its dependency.

On server 5 with SDK 2026.4.0, a `[1,12,77,64]` BF16 attention graph with
the CLIP transpose layout was admitted with 16 planned regions and 11
unique kernels. A single Transformer CLIP encoder layer with the cached
SDXL configuration and synthetic weights captured the original
`aten.le.Tensor` and passed preflight with zero unresolved nodes.
The separate `[1,1,77,77]` FP32 bias EDF was loaded with
the official RNGD runtime. Its device output matched the CPU mask at
every position, including the sign of zero. The SDK returned a prepared
constant and recorded zero NPU Task events for this constant-only call.

The exact 12-head attention build was stopped after over 14 minutes
while the compiler was still working on FP32 contraction and broadcast
addition. The smaller 8-token, 2-head attention FXB built in 147.99 s.
Three different inputs passed `atol=0.005, rtol=0.012`, with all 15
compute steps observed on NPU, 96 task events and zero CPU routes.
Execution including transfer took 2.20–2.89 ms per call.

The preflight, bias test and small FXB are in
`/root/.cache/sdxl-causal-fxb-IRKqik` on server 5. The evidence does not
cover the full SDXL FXB, dynamic masks, large UNet attention, or other
remaining operation families.

To reproduce the small end-to-end attention test with an installed
matching SDK and fxbX, use
`python tests/hardware/probe_static_causal_fxb.py NEW_DIR --heads 2 --tokens 8 --head-width 8`.
