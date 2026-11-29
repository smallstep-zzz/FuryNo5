# Remaining Core ATen overloads by shared cause

The same 192-overload Torch 2.10.0 metadata probe reports **111 → 64** blocked with the default output policy and **105 → 58** with explicit contiguous output. 47 initially blocked overloads now admit at least one sampled signature. The probe uses one selected CPU sample for FP32, BF16, int64 and bool per overload where available.

Frequency counts come from the seven retained model graphs used in the original triage and are unchanged. The admitted dtypes column describes these CPU samples. See the adjacent NPU report for the exact fixtures measured on RNGD.

| Shared cause | Initially blocked | Now blocked | Most frequent overload | Models | Nodes |
|---|---:|---:|---|---:|---:|
| layout_and_view | 8 | 8 | `aten.expand.default` | 5 | 34 |
| lookup_and_index | 3 | 2 | `aten._embedding_bag.default` | 0 | 0 |
| predicate_and_select | 3 | 0 | `aten.logical_and.default` | 0 | 0 |
| normalization_and_dropout | 5 | 2 | `aten._native_batch_norm_legit_no_training.default` | 2 | 21 |
| scan | 1 | 1 | `aten.cumsum.default` | 2 | 19 |
| constructors_and_scalar_outputs | 7 | 6 | `aten._local_scalar_dense.default` | 0 | 0 |
| contraction_distance_and_fft | 4 | 2 | `aten._cdist_forward.default` | 0 | 0 |
| indexed_update | 6 | 6 | `aten.index_put.default` | 0 | 0 |
| integer_bitwise | 6 | 3 | `aten.bitwise_and.Scalar` | 0 | 0 |
| numeric_pointwise | 39 | 19 | `aten.acos.default` | 0 | 0 |
| pooling_and_patch_geometry | 13 | 3 | `aten._adaptive_avg_pool3d.default` | 0 | 0 |
| structured_reduction | 16 | 12 | `aten.amax.default` | 0 | 0 |

## layout_and_view

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten.expand.default` | 5 | 34 | blocked | explicit packing required for noncontiguous tensors |
| `aten.slice.Tensor` | 3 | 4666 | blocked | explicit packing required for noncontiguous tensors |
| `aten.select.int` | 2 | 3507 | blocked | explicit packing required for noncontiguous tensors |
| `aten.permute.default` | 2 | 5 | blocked | explicit packing required for noncontiguous tensors |
| `aten.repeat.default` | 1 | 1 | blocked | positive static dimensions required |
| `aten.as_strided.default` | 0 | 0 | blocked | explicit packing required for noncontiguous tensors |
| `aten.diagonal.default` | 0 | 0 | blocked | explicit packing required for noncontiguous tensors |
| `aten.sym_is_contiguous.default` | 0 | 0 | blocked | only tensor outputs are supported |

## lookup_and_index

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten._embedding_bag.default` | 0 | 0 | blocked | positive static dimensions required |
| `aten.index_select.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.nonzero.default` | 0 | 0 | blocked | positive static dimensions required |

## predicate_and_select

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten.logical_and.default` | 0 | 0 | mixed | float32, bfloat16, bool |
| `aten.logical_or.default` | 0 | 0 | mixed | float32, bfloat16, bool |
| `aten.logical_xor.default` | 0 | 0 | mixed | float32, bfloat16, bool |

## normalization_and_dropout

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten._native_batch_norm_legit_no_training.default` | 2 | 21 | blocked | positive static dimensions required |
| `aten._native_batch_norm_legit.default` | 0 | 0 | blocked | state mutation, tokens and other non-user outputs require an explicit adapter |
| `aten.native_dropout.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.native_group_norm.default` | 0 | 0 | mixed | float32 |
| `aten.native_layer_norm.default` | 0 | 0 | admitted | float32, bfloat16 |

## scan

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten.cumsum.default` | 2 | 19 | blocked | only explicit int32 cumsum is qualified for dynamic inputs |

## constructors_and_scalar_outputs

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten._local_scalar_dense.default` | 0 | 0 | blocked | only tensor outputs are supported |
| `aten.empty.memory_format` | 0 | 0 | blocked | no public EDF region rule |
| `aten.empty_strided.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.fill.Scalar` | 0 | 0 | admitted | float32, bfloat16, int64, bool |
| `aten.rand.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.randn.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.randperm.default` | 0 | 0 | blocked | no public EDF region rule |

## contraction_distance_and_fft

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten._cdist_forward.default` | 0 | 0 | admitted | float32 |
| `aten._fft_r2c.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten._pdist_forward.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.addmm.default` | 0 | 0 | mixed | float32, bfloat16 |

## indexed_update

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten.index_put.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.masked_scatter.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.scatter.src` | 0 | 0 | blocked | no public EDF region rule |
| `aten.scatter.value` | 0 | 0 | blocked | no public EDF region rule |
| `aten.scatter_add.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.scatter_reduce.two` | 0 | 0 | blocked | no public EDF region rule |

## integer_bitwise

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten.bitwise_and.Scalar` | 0 | 0 | blocked | no public EDF region rule |
| `aten.bitwise_and.Tensor` | 0 | 0 | mixed | bool |
| `aten.bitwise_or.Scalar` | 0 | 0 | blocked | no public EDF region rule |
| `aten.bitwise_or.Tensor` | 0 | 0 | mixed | bool |
| `aten.bitwise_xor.Scalar` | 0 | 0 | blocked | no public EDF region rule |
| `aten.bitwise_xor.Tensor` | 0 | 0 | mixed | bool |

## numeric_pointwise

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten.acos.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.acosh.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.asin.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.asinh.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.atan.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.atan2.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.atan2.out` | 0 | 0 | blocked | state mutation, tokens and other non-user outputs require an explicit adapter |
| `aten.atanh.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.ceil.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.clamp.Tensor` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.cosh.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.div.Scalar` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.div.Scalar_mode` | 0 | 0 | mixed | float32 |
| `aten.div.Tensor_mode` | 0 | 0 | mixed | float32 |
| `aten.elu.default` | 0 | 0 | admitted | float32, bfloat16 |
| `aten.erf.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.expm1.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.floor.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.fmod.Scalar` | 0 | 0 | blocked | no public EDF region rule |
| `aten.fmod.Tensor` | 0 | 0 | blocked | no public EDF region rule |
| `aten.hardtanh.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.leaky_relu.default` | 0 | 0 | admitted | float32, bfloat16 |
| `aten.log.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.log10.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.log1p.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.log2.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.maximum.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.minimum.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.pow.Scalar` | 0 | 0 | blocked | no public EDF region rule |
| `aten.pow.Tensor_Tensor` | 0 | 0 | blocked | no public EDF region rule |
| `aten.reciprocal.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.remainder.Scalar` | 0 | 0 | blocked | no public EDF region rule |
| `aten.remainder.Tensor` | 0 | 0 | blocked | no public EDF region rule |
| `aten.round.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.sinh.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.sqrt.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.tan.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.tanh.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.trunc.default` | 0 | 0 | mixed | float32, bfloat16 |

## pooling_and_patch_geometry

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten._adaptive_avg_pool3d.default` | 0 | 0 | admitted | float32, bfloat16 |
| `aten.adaptive_avg_pool1d.default` | 0 | 0 | admitted | float32, bfloat16 |
| `aten.avg_pool1d.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.avg_pool2d.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.avg_pool3d.default` | 0 | 0 | mixed | float32 |
| `aten.col2im.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.max_pool2d_with_indices.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.max_pool3d_with_indices.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.reflection_pad1d.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.reflection_pad2d.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.reflection_pad3d.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.replication_pad2d.default` | 0 | 0 | mixed | float32, bfloat16 |
| `aten.replication_pad3d.default` | 0 | 0 | mixed | float32, bfloat16 |

## structured_reduction

| Overload | Models | Nodes | Preflight | Admitted dtypes or first remaining blocker |
|---|---:|---:|---|---|
| `aten.amax.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.amin.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.any.default` | 0 | 0 | mixed | float32, bfloat16, bool |
| `aten.any.dim` | 0 | 0 | mixed | float32, bfloat16, bool |
| `aten.any.dims` | 0 | 0 | mixed | float32, bfloat16, bool |
| `aten.argmax.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.argmin.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.max.dim` | 0 | 0 | blocked | no public EDF region rule |
| `aten.mean.default` | 0 | 0 | admitted | float32, bfloat16 |
| `aten.min.dim` | 0 | 0 | blocked | no public EDF region rule |
| `aten.prod.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.prod.dim_int` | 0 | 0 | blocked | no public EDF region rule |
| `aten.sort.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.topk.default` | 0 | 0 | blocked | no public EDF region rule |
| `aten.var.correction` | 0 | 0 | blocked | no public EDF region rule |
| `aten.var.dim` | 0 | 0 | blocked | no public EDF region rule |
