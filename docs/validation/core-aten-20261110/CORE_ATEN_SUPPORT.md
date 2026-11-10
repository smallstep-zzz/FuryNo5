# Core ATen inference support ledger

Baseline: Torch 2.10.0+cpu; 192 core overloads, 185 in inference scope. Corpus: 7 models.

Counts are metadata/feature evidence, not universal operator support. Unknown is not unsupported hardware.

## Repair order

| Operator | Blocked models | Direct nodes | All models | Occurrences |
|---|---:|---:|---:|---:|
| `aten.transpose.int` | 5 | 317 | 6 | 471 |
| `aten.expand.default` | 5 | 13 | 5 | 34 |
| `aten.matmul.default` | 4 | 186 | 4 | 186 |
| `aten.softmax.int` | 4 | 30 | 4 | 30 |
| `aten.zeros.default` | 4 | 22 | 4 | 22 |
| `aten.__and__.Tensor` | 4 | 8 | 4 | 8 |
| `aten.index.Tensor` | 4 | 6 | 4 | 6 |
| `aten.new_ones.default` | 4 | 4 | 4 | 4 |
| `aten.where.ScalarOther` | 4 | 4 | 4 | 4 |
| `<built-in function getitem>` | 3 | 116 | 4 | 117 |
| `aten._to_copy.default` | 3 | 103 | 6 | 793 |
| `aten.cat.default` | 3 | 40 | 4 | 41 |
| `aten.add.Tensor` | 3 | 33 | 7 | 1800 |
| `aten.clone.default` | 3 | 22 | 6 | 2480 |
| `aten.alias.default` | 3 | 3 | 3 | 3 |
| `aten.le.Tensor` | 3 | 3 | 3 | 3 |
| `aten.slice.Tensor` | 2 | 1261 | 3 | 4666 |
| `aten.mul.Tensor` | 2 | 72 | 6 | 2256 |
| `aten._unsafe_view.default` | 2 | 30 | 2 | 30 |
| `aten.conv1d.default` | 2 | 28 | 3 | 30 |
| `aten.squeeze.dim` | 2 | 28 | 2 | 28 |
| `aten.neg.default` | 2 | 24 | 2 | 60 |
| `aten.conv2d.default` | 2 | 21 | 3 | 41 |
| `aten.cumsum.default` | 2 | 19 | 2 | 19 |
| `aten.split.Tensor` | 2 | 16 | 2 | 16 |
| `aten.unsqueeze.default` | 2 | 7 | 5 | 1389 |
| `aten.embedding.default` | 2 | 3 | 4 | 7 |
| `aten.cos.default` | 2 | 2 | 2 | 2 |
| `aten.ge.Scalar` | 2 | 2 | 2 | 2 |
| `aten.sin.default` | 2 | 2 | 2 | 2 |
| `aten.select.int` | 1 | 2268 | 2 | 3507 |
| `aten.copy.default` | 1 | 1156 | 1 | 1156 |
| `aten.select_scatter.default` | 1 | 1156 | 1 | 1156 |
| `aten.slice_scatter.default` | 1 | 1138 | 1 | 1138 |
| `aten.pad.default` | 1 | 90 | 1 | 90 |
| `aten.exp.default` | 1 | 72 | 1 | 72 |
| `aten.type_as.default` | 1 | 61 | 1 | 61 |
| `aten.view.default` | 1 | 60 | 7 | 487 |
| `aten._native_batch_norm_legit_no_training.default` | 1 | 20 | 2 | 21 |
| `aten.silu.default` | 1 | 18 | 2 | 76 |
| `aten.eye.default` | 1 | 18 | 1 | 18 |
| `aten.masked_fill.Scalar` | 1 | 18 | 1 | 18 |
| `aten.ones.default` | 1 | 18 | 1 | 18 |
| `aten.softplus.default` | 1 | 18 | 1 | 18 |
| `aten.split_with_sizes.default` | 1 | 18 | 1 | 18 |
| `aten.tril.default` | 1 | 18 | 1 | 18 |
| `aten.triu.default` | 1 | 18 | 1 | 18 |
| `aten.zeros_like.default` | 1 | 18 | 1 | 18 |
| `aten.scaled_dot_product_attention.default` | 1 | 12 | 2 | 20 |
| `aten.sub.Tensor` | 1 | 1 | 5 | 127 |
| `aten.permute.default` | 1 | 1 | 2 | 5 |
| `aten.adaptive_avg_pool2d.default` | 1 | 1 | 1 | 1 |
| `aten.diff.default` | 1 | 1 | 1 | 1 |
| `aten.eq.Tensor` | 1 | 1 | 1 | 1 |
| `aten.gather.default` | 1 | 1 | 1 | 1 |
| `aten.max_pool2d.default` | 1 | 1 | 1 | 1 |
| `aten.ne.Scalar` | 1 | 1 | 1 | 1 |
| `aten.repeat.default` | 1 | 1 | 1 | 1 |

## Pinned Core ATen ledger

| Operator | Scope | Status | Models | Direct gaps | NPU feature cases |
|---|---|---|---:|---:|---:|
| `aten._adaptive_avg_pool2d.default` | inference | unknown | 0 | 0 | 0 |
| `aten._adaptive_avg_pool2d_backward.default` | excluded_training_only | excluded_training_only | 0 | 0 | 0 |
| `aten._adaptive_avg_pool3d.default` | inference | unknown | 0 | 0 | 0 |
| `aten._cdist_forward.default` | inference | unknown | 0 | 0 | 0 |
| `aten._embedding_bag.default` | inference | unknown | 0 | 0 | 0 |
| `aten._fft_r2c.default` | inference | unknown | 0 | 0 | 0 |
| `aten._local_scalar_dense.default` | inference | unknown | 0 | 0 | 0 |
| `aten._log_softmax.default` | inference | unknown | 0 | 0 | 0 |
| `aten._native_batch_norm_legit.default` | conditional_inference | unknown | 0 | 0 | 0 |
| `aten._native_batch_norm_legit.no_stats` | conditional_inference | unknown | 0 | 0 | 0 |
| `aten._native_batch_norm_legit_no_training.default` | conditional_inference | rule_or_contract_gap | 2 | 20 | 0 |
| `aten._pdist_forward.default` | inference | unknown | 0 | 0 | 0 |
| `aten._softmax.default` | inference | unknown | 0 | 0 | 0 |
| `aten._to_copy.default` | inference | partial_feature_verified | 6 | 103 | 1 |
| `aten.abs.default` | inference | unknown | 0 | 0 | 0 |
| `aten.acos.default` | inference | unknown | 0 | 0 | 0 |
| `aten.acosh.default` | inference | unknown | 0 | 0 | 0 |
| `aten.adaptive_avg_pool1d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.add.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.add.Tensor` | inference | partial_feature_verified | 7 | 33 | 6 |
| `aten.addmm.default` | inference | unknown | 0 | 0 | 0 |
| `aten.alias.default` | inference | rule_or_contract_gap | 3 | 3 | 0 |
| `aten.amax.default` | inference | unknown | 0 | 0 | 0 |
| `aten.amin.default` | inference | unknown | 0 | 0 | 0 |
| `aten.any.default` | inference | unknown | 0 | 0 | 0 |
| `aten.any.dim` | inference | unknown | 0 | 0 | 0 |
| `aten.any.dims` | inference | unknown | 0 | 0 | 0 |
| `aten.arange.start_step` | inference | unknown | 0 | 0 | 0 |
| `aten.argmax.default` | inference | unknown | 0 | 0 | 0 |
| `aten.argmin.default` | inference | unknown | 0 | 0 | 0 |
| `aten.as_strided.default` | inference | unknown | 0 | 0 | 0 |
| `aten.asin.default` | inference | unknown | 0 | 0 | 0 |
| `aten.asinh.default` | inference | unknown | 0 | 0 | 0 |
| `aten.atan.default` | inference | unknown | 0 | 0 | 0 |
| `aten.atan2.default` | inference | unknown | 0 | 0 | 0 |
| `aten.atan2.out` | inference | unknown | 0 | 0 | 0 |
| `aten.atanh.default` | inference | unknown | 0 | 0 | 0 |
| `aten.avg_pool1d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.avg_pool2d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.avg_pool2d_backward.default` | excluded_training_only | excluded_training_only | 0 | 0 | 0 |
| `aten.avg_pool3d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.bitwise_and.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.bitwise_and.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.bitwise_not.default` | inference | unknown | 0 | 0 | 0 |
| `aten.bitwise_or.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.bitwise_or.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.bitwise_xor.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.bitwise_xor.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.bmm.default` | inference | unknown | 0 | 0 | 0 |
| `aten.cat.default` | inference | rule_or_contract_gap | 4 | 40 | 0 |
| `aten.ceil.default` | inference | unknown | 0 | 0 | 0 |
| `aten.clamp.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.clamp.default` | inference | unknown | 0 | 0 | 0 |
| `aten.clone.default` | inference | partial_feature_verified | 6 | 22 | 1 |
| `aten.col2im.default` | inference | unknown | 0 | 0 | 0 |
| `aten.constant_pad_nd.default` | inference | unknown | 0 | 0 | 0 |
| `aten.convolution.default` | inference | unknown | 0 | 0 | 0 |
| `aten.convolution_backward.default` | excluded_training_only | excluded_training_only | 0 | 0 | 0 |
| `aten.copy.default` | inference | rule_or_contract_gap | 1 | 1156 | 0 |
| `aten.cos.default` | inference | rule_or_contract_gap | 2 | 2 | 0 |
| `aten.cosh.default` | inference | unknown | 0 | 0 | 0 |
| `aten.cumsum.default` | inference | rule_or_contract_gap | 2 | 19 | 0 |
| `aten.diagonal.default` | inference | unknown | 0 | 0 | 0 |
| `aten.div.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.div.Scalar_mode` | inference | unknown | 0 | 0 | 0 |
| `aten.div.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.div.Tensor_mode` | inference | unknown | 0 | 0 | 0 |
| `aten.elu.default` | inference | unknown | 0 | 0 | 0 |
| `aten.embedding.default` | inference | partial_metadata_admission | 4 | 3 | 0 |
| `aten.embedding_dense_backward.default` | excluded_training_only | excluded_training_only | 0 | 0 | 0 |
| `aten.empty.memory_format` | inference | unknown | 0 | 0 | 0 |
| `aten.empty_strided.default` | inference | unknown | 0 | 0 | 0 |
| `aten.eq.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.eq.Tensor` | inference | rule_or_contract_gap | 1 | 1 | 0 |
| `aten.erf.default` | inference | unknown | 0 | 0 | 0 |
| `aten.exp.default` | inference | rule_or_contract_gap | 1 | 72 | 0 |
| `aten.expand.default` | inference | partial_metadata_admission | 5 | 13 | 0 |
| `aten.expm1.default` | inference | unknown | 0 | 0 | 0 |
| `aten.fill.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.flip.default` | inference | unknown | 0 | 0 | 0 |
| `aten.floor.default` | inference | unknown | 0 | 0 | 0 |
| `aten.fmod.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.fmod.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.full.default` | inference | unknown | 0 | 0 | 0 |
| `aten.full_like.default` | inference | unknown | 0 | 0 | 0 |
| `aten.gather.default` | inference | rule_or_contract_gap | 1 | 1 | 0 |
| `aten.ge.Scalar` | inference | rule_or_contract_gap | 2 | 2 | 0 |
| `aten.ge.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.gelu.default` | inference | feature_verified_with_limits | 4 | 0 | 2 |
| `aten.grid_sampler_2d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.gt.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.gt.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.hardtanh.default` | inference | unknown | 0 | 0 | 0 |
| `aten.index.Tensor` | inference | rule_or_contract_gap | 4 | 6 | 0 |
| `aten.index_put.default` | inference | unknown | 0 | 0 | 0 |
| `aten.index_select.default` | inference | unknown | 0 | 0 | 0 |
| `aten.isinf.default` | inference | unknown | 0 | 0 | 0 |
| `aten.isnan.default` | inference | unknown | 0 | 0 | 0 |
| `aten.le.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.le.Tensor` | inference | rule_or_contract_gap | 3 | 3 | 0 |
| `aten.leaky_relu.default` | inference | unknown | 0 | 0 | 0 |
| `aten.log.default` | inference | unknown | 0 | 0 | 0 |
| `aten.log10.default` | inference | unknown | 0 | 0 | 0 |
| `aten.log1p.default` | inference | unknown | 0 | 0 | 0 |
| `aten.log2.default` | inference | unknown | 0 | 0 | 0 |
| `aten.logical_and.default` | inference | unknown | 0 | 0 | 0 |
| `aten.logical_not.default` | inference | unknown | 0 | 0 | 0 |
| `aten.logical_or.default` | inference | unknown | 0 | 0 | 0 |
| `aten.logical_xor.default` | inference | unknown | 0 | 0 | 0 |
| `aten.lt.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.lt.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.masked_scatter.default` | inference | unknown | 0 | 0 | 0 |
| `aten.max.dim` | inference | unknown | 0 | 0 | 0 |
| `aten.max_pool2d_with_indices.default` | inference | unknown | 0 | 0 | 0 |
| `aten.max_pool2d_with_indices_backward.default` | excluded_training_only | excluded_training_only | 0 | 0 | 0 |
| `aten.max_pool3d_with_indices.default` | inference | unknown | 0 | 0 | 0 |
| `aten.maximum.default` | inference | unknown | 0 | 0 | 0 |
| `aten.mean.default` | inference | unknown | 0 | 0 | 0 |
| `aten.mean.dim` | inference | feature_verified_with_limits | 2 | 0 | 4 |
| `aten.min.dim` | inference | unknown | 0 | 0 | 0 |
| `aten.minimum.default` | inference | unknown | 0 | 0 | 0 |
| `aten.mm.default` | inference | unknown | 0 | 0 | 0 |
| `aten.mul.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.mul.Tensor` | inference | partial_feature_verified | 6 | 72 | 6 |
| `aten.native_dropout.default` | conditional_inference | unknown | 0 | 0 | 0 |
| `aten.native_group_norm.default` | inference | unknown | 0 | 0 | 0 |
| `aten.native_group_norm_backward.default` | excluded_training_only | excluded_training_only | 0 | 0 | 0 |
| `aten.native_layer_norm.default` | inference | unknown | 0 | 0 | 0 |
| `aten.native_layer_norm_backward.default` | excluded_training_only | excluded_training_only | 0 | 0 | 0 |
| `aten.ne.Scalar` | inference | rule_or_contract_gap | 1 | 1 | 0 |
| `aten.ne.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.neg.default` | inference | partial_metadata_admission | 2 | 24 | 0 |
| `aten.nonzero.default` | inference | unknown | 0 | 0 | 0 |
| `aten.permute.default` | inference | rule_or_contract_gap | 2 | 1 | 0 |
| `aten.pow.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.pow.Tensor_Scalar` | inference | feature_verified_with_limits | 2 | 0 | 2 |
| `aten.pow.Tensor_Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.prod.default` | inference | unknown | 0 | 0 | 0 |
| `aten.prod.dim_int` | inference | unknown | 0 | 0 | 0 |
| `aten.rand.default` | inference | unknown | 0 | 0 | 0 |
| `aten.randn.default` | inference | unknown | 0 | 0 | 0 |
| `aten.randperm.default` | inference | unknown | 0 | 0 | 0 |
| `aten.reciprocal.default` | inference | unknown | 0 | 0 | 0 |
| `aten.reflection_pad1d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.reflection_pad2d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.reflection_pad3d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.relu.default` | inference | metadata_admitted_only | 2 | 0 | 0 |
| `aten.remainder.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.remainder.Tensor` | inference | unknown | 0 | 0 | 0 |
| `aten.repeat.default` | inference | rule_or_contract_gap | 1 | 1 | 0 |
| `aten.replication_pad2d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.replication_pad3d.default` | inference | unknown | 0 | 0 | 0 |
| `aten.resize_.default` | inference | unknown | 0 | 0 | 0 |
| `aten.round.default` | inference | unknown | 0 | 0 | 0 |
| `aten.rsqrt.default` | inference | feature_verified_with_limits | 6 | 0 | 6 |
| `aten.scalar_tensor.default` | inference | unknown | 0 | 0 | 0 |
| `aten.scatter.src` | inference | unknown | 0 | 0 | 0 |
| `aten.scatter.value` | inference | unknown | 0 | 0 | 0 |
| `aten.scatter_add.default` | inference | unknown | 0 | 0 | 0 |
| `aten.scatter_reduce.two` | inference | unknown | 0 | 0 | 0 |
| `aten.select.int` | inference | partial_metadata_admission | 2 | 2268 | 0 |
| `aten.select_scatter.default` | inference | rule_or_contract_gap | 1 | 1156 | 0 |
| `aten.sigmoid.default` | inference | feature_verified_with_limits | 1 | 0 | 2 |
| `aten.sign.default` | inference | unknown | 0 | 0 | 0 |
| `aten.sin.default` | inference | rule_or_contract_gap | 2 | 2 | 0 |
| `aten.sinh.default` | inference | unknown | 0 | 0 | 0 |
| `aten.slice.Tensor` | inference | partial_metadata_admission | 3 | 1261 | 0 |
| `aten.slice_scatter.default` | inference | rule_or_contract_gap | 1 | 1138 | 0 |
| `aten.sort.default` | inference | unknown | 0 | 0 | 0 |
| `aten.split_with_sizes.default` | inference | rule_or_contract_gap | 1 | 18 | 0 |
| `aten.sqrt.default` | inference | unknown | 0 | 0 | 0 |
| `aten.squeeze.dim` | inference | rule_or_contract_gap | 2 | 28 | 0 |
| `aten.squeeze.dims` | inference | unknown | 0 | 0 | 0 |
| `aten.sub.Scalar` | inference | unknown | 0 | 0 | 0 |
| `aten.sub.Tensor` | inference | partial_feature_verified | 5 | 1 | 6 |
| `aten.sum.dim_IntList` | inference | feature_verified_with_limits | 5 | 0 | 8 |
| `aten.sym_is_contiguous.default` | inference | unknown | 0 | 0 | 0 |
| `aten.sym_numel.default` | inference | unknown | 0 | 0 | 0 |
| `aten.sym_size.int` | inference | unknown | 0 | 0 | 0 |
| `aten.sym_storage_offset.default` | inference | unknown | 0 | 0 | 0 |
| `aten.sym_stride.int` | inference | unknown | 0 | 0 | 0 |
| `aten.tan.default` | inference | unknown | 0 | 0 | 0 |
| `aten.tanh.default` | inference | unknown | 0 | 0 | 0 |
| `aten.topk.default` | inference | unknown | 0 | 0 | 0 |
| `aten.trunc.default` | inference | unknown | 0 | 0 | 0 |
| `aten.unsqueeze.default` | inference | partial_metadata_admission | 5 | 7 | 0 |
| `aten.upsample_bilinear2d.vec` | inference | unknown | 1 | 0 | 0 |
| `aten.upsample_nearest2d.vec` | inference | unknown | 0 | 0 | 0 |
| `aten.var.correction` | inference | unknown | 0 | 0 | 0 |
| `aten.var.dim` | inference | unknown | 0 | 0 | 0 |
| `aten.view.default` | inference | partial_metadata_admission | 7 | 60 | 0 |
| `aten.where.self` | inference | unknown | 0 | 0 | 0 |

## Observed operators outside the core baseline

| Operator | Status | Models | Direct gaps |
|---|---|---:|---:|
| `<built-in function getitem>` | rule_or_contract_gap | 4 | 116 |
| `aten.__and__.Tensor` | rule_or_contract_gap | 4 | 8 |
| `aten._unsafe_view.default` | rule_or_contract_gap | 2 | 30 |
| `aten.adaptive_avg_pool2d.default` | rule_or_contract_gap | 1 | 1 |
| `aten.arange.default` | metadata_admitted_only | 5 | 0 |
| `aten.conv1d.default` | partial_feature_verified | 3 | 28 |
| `aten.conv2d.default` | rule_or_contract_gap | 3 | 21 |
| `aten.diff.default` | rule_or_contract_gap | 1 | 1 |
| `aten.eye.default` | rule_or_contract_gap | 1 | 18 |
| `aten.linear.default` | metadata_admitted_only | 7 | 0 |
| `aten.masked_fill.Scalar` | rule_or_contract_gap | 1 | 18 |
| `aten.matmul.default` | rule_or_contract_gap | 4 | 186 |
| `aten.max_pool2d.default` | rule_or_contract_gap | 1 | 1 |
| `aten.new_ones.default` | rule_or_contract_gap | 4 | 4 |
| `aten.ones.default` | rule_or_contract_gap | 1 | 18 |
| `aten.pad.default` | rule_or_contract_gap | 1 | 90 |
| `aten.scaled_dot_product_attention.default` | rule_or_contract_gap | 2 | 12 |
| `aten.silu.default` | partial_feature_verified | 2 | 18 |
| `aten.softmax.int` | rule_or_contract_gap | 4 | 30 |
| `aten.softplus.default` | rule_or_contract_gap | 1 | 18 |
| `aten.split.Tensor` | rule_or_contract_gap | 2 | 16 |
| `aten.transpose.int` | partial_feature_verified | 6 | 317 |
| `aten.tril.default` | rule_or_contract_gap | 1 | 18 |
| `aten.triu.default` | rule_or_contract_gap | 1 | 18 |
| `aten.type_as.default` | rule_or_contract_gap | 1 | 61 |
| `aten.where.ScalarOther` | rule_or_contract_gap | 4 | 4 |
| `aten.zeros.default` | rule_or_contract_gap | 4 | 22 |
| `aten.zeros_like.default` | rule_or_contract_gap | 1 | 18 |
