# Core ATen output boundaries and floating reductions

The same 192-overload preflight and four dtype selections reduced the count
with no admitted sample from 64 to 41. No previously admitted overload became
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
