# Core ATen output boundaries and shared RNGD rules

The same 192-overload preflight and four dtype selections reduced the count
with no admitted sample from 64 to 41, then to 15. No previously admitted overload became
fully blocked. This is an admission count across sampled contracts. It does
not qualify all dtypes, shapes, or graph placements for those overloads.

| Change | Overloads with a newly admitted sample | Verification |
| --- | ---: | --- |
| Storage-proven views, zero-size repeat, layout predicate, allocations, scalar return | 11 | Exact view layout and values following FP32/BF16 NPU compute, metadata-only CPU package replay |
| Eval BatchNorm with full tuple | 2 | Both overloads × FP32/BF16 on NPU, including the required empty auxiliary outputs |
| `log1p`, `expm1` | 2 | FP32/BF16 on NPU with signed zero, subnormal, NaN, infinity and domain checks |
| `var` and ordered extrema, including index results | 8 | FP32/BF16 on NPU, static keepdim/multi-axis shapes, exact indices and signed zero/NaN checks |

The two RNGD reports record 34 passing small FXBs on servers 3 and 5. The
official trace confirmed every expected compute graph, with zero traced CPU
fallback routes. The metadata-only allocation, view and scalar contracts do
not contribute NPU executions of their own. Index results are computed on the
NPU as checked int32, then widened losslessly at the declared CPU return.
Returning an index to another accelerator operation needs a separate contract.

Output boundary support requires [fxbX #32](https://github.com/smallstep-zzz/fxbX/pull/32).
FuryNo5 retains the earlier path when the installed consumer does not advertise
that contract. Sampled successes do not establish all cases for any inference
model.

The [server 3](follow-up-3.json) and [server 5](follow-up-5.json) follow-ups
record 64 additional passing native FXBs and 324 changed-input comparisons.
Together the two passes qualify 98 native cases with zero traced CPU fallback.
Only executions that passed both the numerical and trace gates count here.

The follow-up covers inverse trig and hyperbolic math, checked indexed updates,
masked scatter, indexed 2D/3D max pooling, `col2im`, condensed distances, and
scalar integer promotion. FP32 and BF16 fixtures pass for base-two scalar
power and positive power-of-two scalar modulus. `atan2` broadcast staging and
aligned slabs pass for the reference 5×5 output. `sort` and `topk` have verified
final-axis cases on small tensors. First-axis sort is still blocked in the
unchanged preflight, and a wider batch timed out during compiler planning.

The probe still blocks these 15 overloads in every sampled signature.

| Cause | Overloads | Observed constraint |
| --- | --- | --- |
| Data-dependent output | `_embedding_bag`, `nonzero` | Both need output contracts for data-dependent sizes. The direct SDK probe also stopped during compilation. |
| Complex ABI | `_fft_r2c` | The small direct SDK graph was rejected. |
| External mutation | `atan2.out` | The exporter rejects caller-owned output buffer writeback without an explicit mutation contract. |
| Floating accumulation | `cumsum`, `prod.default`, `prod.dim_int` | FP32 scan still lacks a qualified route. The candidate product built, but its BF16 full reduction errored by 0.017578125 in one sample. |
| Dynamic arithmetic | `fmod.Tensor`, `remainder.Tensor`, `pow.Tensor_Tensor`, `tan` | The direct SDK rejected the tested tensor arithmetic and tangent graphs. |
| Random state | `rand`, `randn`, `randperm` | Random stream ownership and advancement need an explicit runtime contract. |
| Rank selection | `sort.default` | The original probe reduces the first axis. Small final-axis NPU sorting passed. |

FP32 `sinh` and `cosh` remain guarded. Near 89, the NPU produced finite
mathematical values while the tested PyTorch FP32 vector reference returned
infinity. BF16 passed the fixed comparison and is qualified separately.
