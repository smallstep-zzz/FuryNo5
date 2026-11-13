# RNGD vision and decision boundary checks

Furiosa Torch 2026.4.0 with eight fused PEs and Single mesh was used for
the device tests. [SDK release documentation](https://developer.furiosa.ai/latest/en/whatsnew/release-2026.4.0.html)

Server 3 was used for OCR compiler tests while its
existing NPU service was running. Servers 5 and 25 ran the NPU probes.
Raw outputs are under `/root/.cache/five-models-20261113/fix-c1` on
the corresponding servers. The following results qualify the named
regions and input contracts.

## Vision

| Region | Input | Build | NPU evidence and accuracy |
| --- | --- | ---: | --- |
| RF-DETR Nano patch | FP32 `[1,3,384,384]`, bias | 11.23 s | 25/25 steps, maximum absolute error 2.38e-6 |
| RF-DETR Seg Nano patch | FP32 `[1,3,312,312]`, bias | 12.09 s | 41/41 steps, maximum absolute error 2.38e-6 |
| DA3 Small patch | FP32 `[1,3,280,280]`, bias | 33.91 s | 25/25 steps, maximum absolute error 7.63e-6 |
| RF-DETR sinusoidal encoding | FP32 `[1,256,4]` coordinates | 3.83 s | 2 Tasks on each of two inputs, maximum absolute error 6.56e-7 |
| PaddleOCR recognition Conv/56 | FP32 `[1,120,1,40]`, depthwise 1×7 | See receipt | Independent FXB replay passed at atol=2e-6, rtol=3e-5 |
| PaddleOCR detector Conv/55 | FP32 `[1,96,1,1]` to 24 channels, bias | 1.79 s | 1/1 step, maximum absolute error 9.54e-7 |

The patch tests use checkpoint weights and full patch-layer resolution.
The bias stays FP32 and is applied once per output channel. The
singleton-spatial case reduces over features without exposing a
singleton patch axis to the compiler. The horizontal depthwise route
uses existing indexed patch packing followed by FP32 multiply and
reduction. It retains dense NCHW output. All accepted device cases
used disabled CPU fallback and recorded zero model CPU routes.

The RF-DETR SDK route folds only the input-independent arithmetic from
the FP32 `arange` through `floor` and `pow`. The original FP32
frequency table is bound as a buffer. The position input, sin and cos
stay in the graph. Both complete checkpoint graphs passed a CPU
comparison after this change. The detector head compiled independently
on server 3. A population panic in the detector neck was reproduced
with Conv/55 alone and repaired with the public TCL patch kernel.
The original whole-detector compiler ID `O14222` has no demonstrated
mapping to that node. Whole detector, recognition and depth outputs
still require end-to-end qualification.

The next whole-graph checks stop at transpose in RF-DETR Nano
(165 gaps) and Seg Nano (204), and at permute in DA3 Small (308).
These are static admission counts.

## Decision heads and precision

- Julia's whole graph reached zero static gaps, with 2,577 regions and
  122 unique signatures. Checked int32 index and mask inputs preserved
  the actual CPU logits. The generic row gather and numeric score
  select passed exact NPU tests in both direct and clamped forms and
  rejected an upper-out-of-range index. Julia's first full build
  failed in tactic population for the numeric score mask. With the
  corrected fixed-axis mask, the 40-token model published a 7.33 MB FXB
  execution package with external weights. Five independent replays
  each confirmed all 2,577 NPU steps and zero CPU routes. The replay
  allowed no producer imports or compiler calls and passed the .02/.02
  comparison. The final flattened-mask build was verified again with
  five complete traces and took 27.68 s with kernel-cache reuse. Its
  package and receipt are `julia-tail-model-v6.fxbx` and
  `julia-tail-model-v6.fxbx.verified/result.json` under
  `/root/.cache/linear-tiles-followup` on server 5. Laya preflight has 12 gaps in its confidence
  tail. Entropy/count and top-k compiled separately. The joined
  native SDK tail failed scheduling, and isolated native top-k
  changed values by up to 0.0015625. FP32 pairwise min/max gave
  exact values for three test inputs, with a missing Task on one.
- JEV's first FP32 cumulative scan `[1,32,1,64]` reused two retained
  16-head plans. The actual decay stream, reordered heads and
  cancellation/overflow case each matched all 2,048 CPU values bit
  for bit. Each call traced 1,799 NPU steps and took 0.42–0.43 s. This
  execution path remains experimental because of dispatch cost and the
  unqualified whole-graph integration. Pairwise FP32 exp reused two
  65,536-element tiles. The actual and subnormal-stress cases recorded
  5/5 NPU steps each with no mismatches outside the original
  `atol=0, rtol=3e-5` and no nonzero outputs flushed to zero.
  JEV whole-graph preflight dropped from 96 to 72 gaps after the
  exp change. Independent batch-axis tiling was then added for the
  oversized contractions. The real geometry with synthetic operands
  passed four independent FXB replays, keeping each complete K reduction.
  The refreshed whole-model preflight admitted all 48 of those
  contractions and left only the 24 cumulative scans. The exact
  multi-stage scan remains outside the default planner.
- SAM 3.1's retained hybrid qualification matches the current research
  sources byte-for-byte. The 65 LayerNorm sites on two frames had
  130/130 Task-confirmed calls and bit-exact results. The surrounding
  encoder in that diagnostic ran on CPU. A new resident probe checked
  the first and last captured layers plus the flipped-frame last
  layer, including mean, variance, reciprocal standard deviation and
  the BF16 cast. All matched exactly, with zero host transfers within
  the profiled regions. A portable all-NPU encoder needs an execution
  plan for these staged kernels and qualification of the remaining
  MLP affine.

## Wan

- Separating the last FFN affine and gated residual preserved the
  intermediate BF16 round. Real weight and bias with synthetic
  full-size activations traced both resident SDK stages. The FP32
  maximum error was 5.72e-6 and final BF16 maximum error was 0.015625
  (at most 7 of 98,304 values differed). An independently supplied
  CPU affine input made the gated residual bit-exact. The isolated
  candidate passed the recorded .02/.02 comparison, with exact
  differences retained. Whole denoiser integration remains open.
- The VAE's first causal Conv3d compiled after separating the
  time-prefix creation from the spatial convolution. A second input
  exposed wrong SDK prefix values despite confirmed NPU Tasks.
  Reusing the existing TCL constant padding on an explicitly packed
  input gave exact prefixes and traced both stages on three changed
  inputs with no CPU routes. The downstream convolution's maximum
  error was 0.001953125, within the scoped .02/.02 gate. The public
  vector-norm decomposition changes CPU mid-block outputs by up to 0.0625.
  The original whole-VAE `O36789` remains unassigned.
- fxbX now rejects a mismatched Runnable before weight upload. The
  original UMT5 artifact was correctly rejected as compiled fusion 1
  against runtime fusion 8. The matching fusion-8 compilation on
  server 25 continues independently of SSH.

Probe entry points are under `tests/hardware`. Keep the separate trace,
shape, layout and numerical gates when expanding these tests to larger
graphs.

The focused suite passed 68 tests with the installed SDK on server 25.
The fxbX runtime change passed 36 local regressions.
