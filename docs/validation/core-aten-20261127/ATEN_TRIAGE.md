# Core ATen blocked overloads

136 overloads, Torch 2.10.0. Frequency comes from 7 retained model graphs.

Coverage is for the sampled inputs. A zero frequency means the overload was absent from this corpus.
Groups are ordered by their most frequently observed member, using model count then node count.

| Shared family | Overloads | Highest observed overload | Models | Nodes |
|---|---:|---|---:|---:|
| layout_and_view | 10 | `aten.expand.default` | 5 | 34 |
| lookup_and_index | 6 | `aten.embedding.default` | 4 | 7 |
| predicate_and_select | 19 | `aten.le.Tensor` | 3 | 3 |
| normalization_and_dropout | 6 | `aten._native_batch_norm_legit_no_training.default` | 2 | 21 |
| scan | 1 | `aten.cumsum.default` | 2 | 19 |
| constructors_and_scalar_outputs | 7 | `aten._local_scalar_dense.default` | 0 | 0 |
| contraction_distance_and_fft | 4 | `aten._cdist_forward.default` | 0 | 0 |
| indexed_update | 7 | `aten.index_put.default` | 0 | 0 |
| integer_bitwise | 7 | `aten.bitwise_and.Scalar` | 0 | 0 |
| numeric_pointwise | 39 | `aten.acos.default` | 0 | 0 |
| pooling_and_patch_geometry | 14 | `aten._adaptive_avg_pool2d.default` | 0 | 0 |
| structured_reduction | 16 | `aten.amax.default` | 0 | 0 |

## layout_and_view

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten.expand.default` | 5 | 34 | LAYOUT_UNSUPPORTED |
| `aten.slice.Tensor` | 3 | 4666 | LAYOUT_UNSUPPORTED |
| `aten.select.int` | 2 | 3507 | LAYOUT_UNSUPPORTED |
| `aten.permute.default` | 2 | 5 | LAYOUT_UNSUPPORTED |
| `aten.repeat.default` | 1 | 1 | STATIC_SHAPE_REQUIRED |
| `aten.as_strided.default` | 0 | 0 | LAYOUT_UNSUPPORTED |
| `aten.diagonal.default` | 0 | 0 | LAYOUT_UNSUPPORTED |
| `aten.flip.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.squeeze.dims` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.sym_is_contiguous.default` | 0 | 0 | OUTPUT_UNSUPPORTED |

## lookup_and_index

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten.embedding.default` | 4 | 7 | EXECUTION_RULE_GAP |
| `aten.index.Tensor` | 4 | 6 | EXECUTION_RULE_GAP |
| `aten.gather.default` | 1 | 1 | EXECUTION_RULE_GAP |
| `aten._embedding_bag.default` | 0 | 0 | EXECUTION_RULE_GAP, STATIC_SHAPE_REQUIRED |
| `aten.index_select.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.nonzero.default` | 0 | 0 | STATIC_SHAPE_REQUIRED |

## predicate_and_select

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten.le.Tensor` | 3 | 3 | EXECUTION_RULE_GAP |
| `aten.ge.Scalar` | 2 | 2 | EXECUTION_RULE_GAP |
| `aten.eq.Tensor` | 1 | 1 | EXECUTION_RULE_GAP |
| `aten.ne.Scalar` | 1 | 1 | EXECUTION_RULE_GAP |
| `aten.eq.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.ge.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.gt.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.gt.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.isinf.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.isnan.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.le.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.logical_and.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.logical_not.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.logical_or.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.logical_xor.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.lt.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.lt.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.ne.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.where.self` | 0 | 0 | EXECUTION_RULE_GAP |

## normalization_and_dropout

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten._native_batch_norm_legit_no_training.default` | 2 | 21 | STATIC_SHAPE_REQUIRED |
| `aten._log_softmax.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten._native_batch_norm_legit.default` | 0 | 0 | MUTATION_UNSUPPORTED |
| `aten.native_dropout.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.native_group_norm.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.native_layer_norm.default` | 0 | 0 | EXECUTION_RULE_GAP |

## scan

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten.cumsum.default` | 2 | 19 | EXECUTION_RULE_GAP |

## constructors_and_scalar_outputs

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten._local_scalar_dense.default` | 0 | 0 | OUTPUT_UNSUPPORTED |
| `aten.empty.memory_format` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.empty_strided.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.fill.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.rand.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.randn.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.randperm.default` | 0 | 0 | EXECUTION_RULE_GAP |

## contraction_distance_and_fft

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten._cdist_forward.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten._fft_r2c.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten._pdist_forward.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.addmm.default` | 0 | 0 | EXECUTION_RULE_GAP |

## indexed_update

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten.index_put.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.masked_scatter.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.resize_.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.scatter.src` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.scatter.value` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.scatter_add.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.scatter_reduce.two` | 0 | 0 | EXECUTION_RULE_GAP |

## integer_bitwise

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten.bitwise_and.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.bitwise_and.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.bitwise_not.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.bitwise_or.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.bitwise_or.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.bitwise_xor.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.bitwise_xor.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |

## numeric_pointwise

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten.acos.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.acosh.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.asin.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.asinh.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.atan.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.atan2.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.atan2.out` | 0 | 0 | MUTATION_UNSUPPORTED |
| `aten.atanh.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.ceil.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.clamp.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.cosh.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.div.Scalar` | 0 | 0 | EXECUTION_RULE_GAP, OUTPUT_UNSUPPORTED |
| `aten.div.Scalar_mode` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.div.Tensor_mode` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.elu.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.erf.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.expm1.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.floor.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.fmod.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.fmod.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.hardtanh.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.leaky_relu.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.log.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.log10.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.log1p.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.log2.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.maximum.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.minimum.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.pow.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.pow.Tensor_Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.reciprocal.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.remainder.Scalar` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.remainder.Tensor` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.round.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.sinh.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.sqrt.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.tan.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.tanh.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.trunc.default` | 0 | 0 | EXECUTION_RULE_GAP |

## pooling_and_patch_geometry

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten._adaptive_avg_pool2d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten._adaptive_avg_pool3d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.adaptive_avg_pool1d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.avg_pool1d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.avg_pool2d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.avg_pool3d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.col2im.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.max_pool2d_with_indices.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.max_pool3d_with_indices.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.reflection_pad1d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.reflection_pad2d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.reflection_pad3d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.replication_pad2d.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.replication_pad3d.default` | 0 | 0 | EXECUTION_RULE_GAP |

## structured_reduction

| Overload | Models | Nodes | Failure codes |
|---|---:|---:|---|
| `aten.amax.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.amin.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.any.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.any.dim` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.any.dims` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.argmax.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.argmin.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.max.dim` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.mean.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.min.dim` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.prod.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.prod.dim_int` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.sort.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.topk.default` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.var.correction` | 0 | 0 | EXECUTION_RULE_GAP |
| `aten.var.dim` | 0 | 0 | EXECUTION_RULE_GAP |
