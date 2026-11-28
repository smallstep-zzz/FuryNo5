# Core ATen output boundaries and shared RNGD rules

The same 192-overload preflight and four dtype selections reduced the count
with no admitted sample from 64 to 41, then to 15, 11, 10, and 9. No previously admitted overload became
fully blocked. This is an admission count across sampled contracts. It does
not qualify all dtypes, shapes, or graph placements for those overloads.

The subsequent complex-return pass qualifies bounded FP32 `_fft_r2c` on the
last axis with widths 2 through 64.  The physical NPU result is an interleaved
FP32 tensor and the FXBX CPU boundary exposes it as a zero-copy `complex64`
view.  Server 5 passed all three PyTorch normalization modes on 4x8 fixtures:
one-sided backward normalization had maximum absolute error `4.92e-7`, full
orthonormal normalization `2.41e-7`, and one-sided forward normalization
`6.15e-8`.  Each trace had one confirmed NPU graph and zero CPU routes.  This
removes `_fft_r2c` from the fully-blocked sample list once the paired FXBX
boundary contract is installed.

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

The [server 3](output-contract-3.json) and [server 5](output-contract-5.json)
boundary follow-ups add 10 passing FXBs and 50 changed-input comparisons.
Together the three passes recorded 108 passing FXBs and 544 comparisons with
zero traced CPU fallback. The boundary changes cover FP32 tangent near its
poles, a single exact caller-owned `out` buffer, terminal `nonzero` with a
fixed capacity of up to 128 input elements, and a checked single unweighted
sum embedding bag with one or two indices. For `nonzero`, the NPU computes
both the coordinates and their count. The host trims and widens the result.
For `atan2.out`, the host writes the completed NPU output to the original
buffer and returns that same object. For a single embedding bag, synthetic
CPU shape data resolves a BF16 discrepancy in the captured auxiliary ABI.

The probe still blocked these 10 overloads in every sampled signature before the rank-axis pass below.

| Cause | Overloads | Observed constraint |
| --- | --- | --- |
| Floating accumulation | `cumsum`, `prod.default`, `prod.dim_int` | FP32 scan still lacks a qualified route. In `prod` both FP32 forms returned NaN for tested inputs where Torch returned zero or infinity. The device also flushed the smallest FP32 subnormal, and the BF16 full reduction missed tolerance. |
| Dynamic arithmetic | `fmod.Tensor`, `remainder.Tensor`, `pow.Tensor_Tensor` | The direct SDK rejected the tested tensor arithmetic. Scalar rules qualify specific constant divisors or bases. |
| Random state | `rand`, `randn`, `randperm` | Each direct SDK program replayed the same output in four calls, despite trace-confirmed NPU execution. |

FP32 `sinh` and `cosh` remain guarded. Near 89, the NPU produced finite
mathematical values while the tested PyTorch FP32 vector reference returned
infinity. BF16 passed the fixed comparison and is qualified separately.

## Rank selection on a non-final axis

`normalize_rank_axes` rewrites `sort`/`topk` on a non-final axis as permute,
contiguous clone, the verified final-axis rule, and an inverse permute. The
single fused permuted-read kernel had exceeded compiler planning (90–145 s).
The split graph compiles three kernels in about 80–120 s on server 5.

The inverse permute of the index result is returned as a new `index64_view`
descriptor: the NPU int32 index is widened on the CPU and then given the exact
view. It needs fxbX `supports_index64_views`; older consumers get a preflight
`EXECUTION_RULE_GAP` instead of a broken return record.

[Server 5](rank-axis-5.json) passed `sort` (dim 0) and `topk` (k=3, dim 0)
on the 5×5×5 inventory geometry, with NaN and ±infinity, in FP32 and BF16. The
final-axis regressions passed too. All eight were exact over five changed
inputs with every expected graph confirmed and zero CPU routes. Two BF16 runs
first lost NPU profiler spans and were rerun serially; only full-trace runs
count. The rerun static probe admits `sort.default` for FP32/BF16 and leaves
nine fully blocked overloads.
