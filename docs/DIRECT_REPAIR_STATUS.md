# Direct PyTorch model repair — 2026-11-09

Server5 confirms MiniLM FP32, Linear BF16 and DeiT Tiny BF16; generic LFM2,
Qwen3.5-0.8B and ResNet18 remain blocked before NPU execution. No CPU fallback
has been substituted for those failures. Server25's external API was left alone.

| Model/configuration | Numerical/changed input | Repeated calls | Median, including H2D/D2H | Official trace |
|---|---|---|---:|---|
| MiniLM FP32, batch1 seq16 | passed | 10/10 | 1.232 ms | 2 Task events, 0 CPU routes |
| Linear BF16, 16x128→64 | passed | 10/10 | 0.306 ms | 2 Task events, 0 CPU routes |
| DeiT Tiny BF16, 1x3x224x224 | passed | 10/10 | 1.289 ms | 2 Task events, 0 CPU routes |

Synthetic vision pixels test numerical execution, not recognition accuracy. Task
events are raw trace counts, not a count of fused operators. BF16 acceptance does
not establish FP32 support. MiniLM's latest load/export/compile/check experiment
took 108.99 seconds; warm calls exclude preparation, queue waits and profiling.
The retained DeiT Runnable was reused with exact binding/SDK/policy and SHA checks.

## Shared repairs and boundaries

- Compensated `log1p`, low-dtype mean via FP32 accumulation/static reciprocal,
  and two-pass LayerNorm passed small CPU and BF16 NPU tests. `log1p` also passed
  FP32 NPU tests. LayerNorm FP32 shape `[1,197,192]` still has an SDK label error.
- Numeric→bool copies lower to `x != 0`. FP32/BF16 independent NPU tests were
  exact, each with 2 Task events and 0 CPU routes; NaN/signed-zero CPU cases pass.
- BF16 model parameter casting follows the official SDK policy. FP32 models
  remain strict. All-activation casting is off by default; enabling it did not
  fix LFM2's earlier primitive-cast failure and is not a claimed solution.
- Explicit static ungrouped Conv2d packing into matmul passed the real first
  ResNet convolution in BF16: max absolute error 0.00390625, 2 Task events,
  0 CPU routes. It is experimental and is not whole-ResNet acceptance.
- A values-only pooling candidate failed the minimal compile gate because
  `ConstantPadNd` permits only zero padding for these FP32/BF16 paths. Native
  pooling is preserved; the rejected candidate is not applied to model graphs.
- Public option forwarding, deferred `.activate()`, exact retained-artifact
  reuse/integrity checks, close behavior and latest-result reporting are tested.
  Clean file cache is accounted as reclaimable for bounded CPU-worker admission.
  Subsequent cohorts budget at least 125% of each model's recorded peak RSS
  (12 GiB minimum per worker, 8 GiB reserve), rather than assuming small weights
  imply small compiler planning. Unseen-model peaks remain uncertain.

## First remaining blockers

| Model | Confirmed first remaining failure | Hypothesis / next bounded experiment |
|---|---|---|
| Qwen3.5-0.8B BF16, seq16 | `TacticKernel EinsumByDpe`: merged `mm_172`/`permute_402`, output labels `[1,2,0] != [0,1,2]` | SDK layout tactic; isolate that contraction. Shapes include `[16,128,1024]`, `[16,1024]`, `[16,16,128]`. |
| LFM2-350M BF16, seq16 | After the bool repair, `memory explosion ([89,47,4,112,47], [40,47,4,112,47] -> [89,4,112,40,4,112])` in global-compiler `src/lib.rs:60:26`, after 705.09s, peak process RSS about 44.7 GiB | Compiler planning failure, not proof of physical HBM OOM. Next: bounded diagnostic partitions after the bool repair, not repeated whole-model compilation. |
| ResNet18 BF16 | Native non-tile convolution tactic; packing alone still fails. Folding 20 eval Conv/BN pairs was CPU-equivalent (max abs 3.8147e-6), but partition32 then fails `submod_8` offset planning around maxpool/pad/slice/cast | Preserve the native route by default; isolate pooling layout before another full model attempt. |

Input adapters for LFM2/Qwen positions and mask dtypes were compared with original
CPU forwards before compilation, with zero mismatches. Original checkpoint and
`config.json` files were not edited. The compiler errors above are not CPU model
execution evidence: NPU execution stays **unknown/not reached** for failed models.

## Reproduce / locate receipts on server5

```bash
cd /root/TCLMachine_test
.venv/bin/python report.py
cat latest-summary.json
# New output directory required; never overwrite a retained trial.
.venv/bin/python run_model.py minilm --dtype float32 --out runs/manual-minilm
.venv/bin/python run_model.py lfm2 --dtype bfloat16 --partition-size 32 --out runs/manual-lfm-localize
```

`runs/lfm-bool-repair-server5/result.json`,
`runs/text-position-server5/qwen35/result.json`,
`runs/localized-models-server5/resnet18/result.json` and associated compiler logs
retain exact errors. Partition artifacts contain `first_failure.json` when a leaf
fails. A diagnostic split passed a two-part Linear NPU control; arbitrary full
partitioned models remain unqualified. Failed trials have no inference latency.

The independent user examples are in FHA `examples/server5_direct/`, deployed to
`/root/fxbx_tclmachine_test`. Their existing FHA model adapters are distinct from
this generic direct-model preparation API.
