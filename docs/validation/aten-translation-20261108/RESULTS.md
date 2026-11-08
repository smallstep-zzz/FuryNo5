# ATen → emitted TCL evaluation

## Conclusion

The existing finite BF16 contraction converter generated correct TCL for all13
selected positive cases. All13 actually compiled and executed on RNGD; this was
not only a Python AST check or execution of separate handwritten kernels.
All7 invalid/out-of-scope inputs were rejected with the expected reason codes.
This is not a claim of general ATen coverage.

| Layer | Observed result |
|---|---|
| Direct emitted TCL |13/13 compile + independent CPU comparison + official NPU trace |
| Rejection safety |7/7 expected rejections |
| BF16 fused-bias rounding |2D and3D observed0.0625; a wrongly separated BF16 matmul+bias would give0 |
| Selected rule targets | mm, matmul, bmm, linear |
| Natural PyTorch runtime adapter |2D mm and2D biased linear only;5/13 selected cases wired |
| Other selected common ATen targets |19 have NO_TCL_RULE; this says nothing about official SDK support |
| Two-layer PyTorch integration |passed;2 isolated graph-call scopes, CPU routes0, numerical passed |

Tests include rectangular/remainder dimensions, K=1, B=2, absent/None/present bias,
3D linear and shared-batch matmul. Inputs and output are BF16, CPU tolerance
atol=.02,rtol=.02, fusion8, Mesh Single. No CPU model fallback was enabled.
The evaluation overlapped other CPU work and produces **no hardware latency
training labels**. The13 source compiles took5.20s total. Initial assessment job
wall time55.39s included predecessor/queue wait; the focused integration recheck
was7.11s. These are operational durations, not NPU kernel speed claims.

## Limits found

- Correct source generation is broader than the current prepared runtime adapter.
  BMM, matmul aliases,3D linear and bias-free linear remain unwired in that API.
  They are not silently executed on CPU. Existing explicit mm/biased-linear routes
  remain unchanged.
- Conv, activation, normalization, embedding, view/slice, pooling, upsampling and
  attention are not direct rules of this converter. Some have already passed
  separate official SDK/public-decomposition routes, such as BERT. The research
  graph-rule pipeline also contains decompositions/fusions; those are separate
  from a generic ATen→TCL conversion path.
- Training the cost surrogate on more shapes cannot add a new TCL operator rule.
  Missing semantic implementations/adapters still require FHA work and acceptance.

## Trace scope finding

The initial integration check incorrectly requested2 UID groups from one merged
trace. Two different programs both used UID0, despite4 task events and no CPU
route. UID values are not globally unique. Acceptance now runs each prepared FX
node in a separate trace scope and compares the complete two-layer result to CPU.
Both scopes show a verified single-artifact NPU invocation. Existing13-case
source/trace proofs were verified and reused, not needlessly recompiled/rerun.
Unit tests reject missing scopes, CPU routes and wrong numerical results.

## Reproduce / queued work

Use SDK Python with the current TCLMachine source and matching FXBEX scheduler
adapter on PYTHONPATH. RAYON_NUM_THREADS=2 limits interference with the collector.

```bash
python tests/evaluate_aten_translation.py --output reports/NEW \
  --after-job /path/to/current-batch/job
# Focused integration audit; reuse unchanged accepted matrix evidence:
python tests/evaluate_aten_translation.py --output reports/RECHECK \
  --reuse-matrix /path/to/accepted-matrix/summary.json
```

The initial suite was automatically queued after continuous-manager wave7.
The next queued task tests9 vision/audio-relevant operators through official
SDK/public-decomposition routes (conv2d, depthwise conv, conv1d, relu, gelu,
softmax, nearest upsample, maxpool, concat). It waits for the selected current
batch, requires this assessment to pass, and shares the canonical NPU lease.
Failures are recorded per case and are not turned into NPU success; no hidden
LLM/kernel-writing call occurs. The ongoing collection queue remains running.
Source: `tests/evaluate_sdk_operator_routes.py`.
