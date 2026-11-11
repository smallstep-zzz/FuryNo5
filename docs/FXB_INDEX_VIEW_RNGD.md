# Static index views in FXB plans

PyTorch CLIP exports token IDs as `aten.view.default(ids, [-1, 77])` before
embedding. For the captured `int32[1,77]` input this view preserves shape,
dtype, stride and storage offset. The earlier planner emitted a separate layout
region, so the embedding could no longer attach its checked range to the input.

For inference, the planner now binds static `view` and `reshape` results to
their existing tensor ID when both metadata and the bound tensor ABI agree.
The consumer continues to check token IDs before upload. An input shared by
multiple embeddings receives the intersection of their ranges. Reshapes that
change the tensor contract still use the regular layout rules.

Server 25, SDK 2026.4.0, fusion 8, Single mesh. Only the lookup subgraph was
exported, using synthetic BF16 tables at the two SDXL CLIP dimensions and
INT32 token IDs at the captured shape. Both FXBs were read back with fxbX.

| BF16 table | Build | Changed inputs | Invalid IDs | Official NPU task events | CPU routes |
| --- | ---: | --- | --- | ---: | ---: |
| `49408 × 768` | 3.03 s | 3/3 exact | `-1`, `49408` rejected | 6 | 0 |
| `49408 × 1280` | 3.21 s | 3/3 exact | `-1`, `49408` rejected | 6 | 0 |

The isolated artifacts and receipts are in
`/root/.cache/sdxl-embed-fxb-LxRXXW`. The evidence applies to token lookup.
Other SDXL FXB failures remain separate from this validation.
