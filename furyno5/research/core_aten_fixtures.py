"""Small explicit CPU fixtures for ATen dispatcher names missing from OpInfo."""


def fixture(torch, target, dtype):
    """Return (args, kwargs), with inference attributes and bounded tensor sizes."""
    name = target.split('.')[1]
    overload = target.rsplit('.', 1)[-1]
    t = lambda *shape: torch.ones(shape, dtype=dtype)
    axis = -1
    index = torch.tensor([0, 2])
    input2d = lambda: t(4, 8)
    if overload in ('Scalar', 'Scalar_mode', 'Tensor_Scalar'):
        if target == 'aten.pow.Scalar':
            return (2, input2d()), {}
        kwargs = {'rounding_mode': 'trunc'} if overload == 'Scalar_mode' else {}
        return (input2d(), 2), kwargs
    if target == 'aten.atan2.out':
        return (input2d(), input2d()), {'out': torch.empty((4, 8), dtype=dtype)}
    if target == 'aten.clamp.default':
        return (input2d(), 0, 2), {}
    if target == 'aten.scatter.value':
        return (input2d(), 1, torch.tensor([[1, 2], [2, 0]]), 2), {}
    if name in ('_softmax', '_log_softmax'):
        return (input2d(), axis, False), {}
    if name in ('_adaptive_avg_pool2d', '_adaptive_avg_pool3d', 'adaptive_avg_pool1d'):
        axes = {'_adaptive_avg_pool2d': 2, '_adaptive_avg_pool3d': 3, 'adaptive_avg_pool1d': 1}[name]
        return (t(1, 2, *([6] * axes)), [3] * axes), {}
    if name == 'reflection_pad1d':
        return (t(1, 2, 6), [1, 1]), {}
    if name in ('reflection_pad2d', 'reflection_pad3d', 'replication_pad2d', 'replication_pad3d'):
        axes = int(name[-2])
        return (t(1, 2, *([6] * axes)), [1] * (2 * axes)), {}
    if name in ('max_pool2d_with_indices', 'max_pool3d_with_indices'):
        axes = 2 if name == 'max_pool2d_with_indices' else 3
        return (t(1, 2, *([6] * axes)), [2] * axes), {}
    if name == 'native_dropout':
        return (input2d(), .25, False), {}
    if name in ('_native_batch_norm_legit', '_native_batch_norm_legit_no_training'):
        inputs = (t(1, 4, 3, 3), t(4), t(4))
        if name.endswith('_no_training'):
            return (*inputs, t(4), t(4), .1, 1e-5), {}
        if target.endswith('.no_stats'):
            # The no-stats overload requires training=True in eager PyTorch.
            return None
        return (*inputs, t(4), t(4), False, .1, 1e-5), {}
    if name == 'native_group_norm':
        return (t(1, 4, 3, 3), t(4), t(4), 1, 4, 9, 2, 1e-5), {}
    if name == 'convolution':
        return (t(1, 3, 8, 8), t(4, 3, 3, 3), t(4), [1, 1], [1, 1],
                [1, 1], False, [0, 0], 1), {}
    if name == 'col2im':
        return (t(1, 4, 9), [4, 4], [2, 2], [1, 1], [0, 0], [1, 1]), {}
    if name == 'embedding':
        return (t(8, 4), index), {}
    if name == '_embedding_bag':
        return (t(8, 4), index, torch.tensor([0])), {}
    if name == 'index':
        return (input2d(), [index]), {}
    if name == '_cdist_forward':
        return (input2d(), t(3, 8), 2., 0), {}
    if name == '_fft_r2c':
        return (input2d(), [1], 0, True), {}
    if name in ('upsample_nearest2d', 'upsample_bilinear2d'):
        size = (t(1, 2, 3, 3), [6, 6])
        return ((*size, False, None) if name == 'upsample_bilinear2d' else (*size, None)), {}
    if name == '_to_copy':
        return (input2d(),), {'dtype': torch.float32 if dtype != torch.float32 else torch.bfloat16}
    if name == 'copy':
        return (input2d(), input2d()), {}
    if name in ('rand', 'randn', 'empty'):
        return ([4, 8],), {'dtype': dtype}
    if name == 'empty_strided':
        return ([4, 8], [8, 1]), {'dtype': dtype}
    if name == 'scalar_tensor':
        return (2,), {'dtype': dtype}
    if name == 'randperm':
        return (8,), {'dtype': dtype}
    if name in ('alias', 'elu', '_pdist_forward', 'nonzero', 'sym_numel', 'sym_storage_offset', 'sym_is_contiguous'):
        return (input2d(),), {}
    if name in ('sym_size', 'sym_stride'):
        return (input2d(), 1), {}
    if name == '_local_scalar_dense':
        return (t(),), {}
    return None


def no_inference_fixture(target):
    if target == 'aten._native_batch_norm_legit.no_stats':
        return 'This overload has no running statistics and requires training=True in Torch eager CPU.'
    return None
