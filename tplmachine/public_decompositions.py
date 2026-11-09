"""Explicit inference-only public ATen decompositions; no device or CPU fallback."""

def embedding_as_index_select(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    """Forward embedding lookup preserving values and integer index dtype.

    Padding/frequency/sparse options affect gradients, which this route forbids.
    No weight, index or result is moved to CPU here.
    """
    if weight.requires_grad or indices.requires_grad:
        raise ValueError('Embedding decomposition is inference-only; freeze weights first')
    if weight.ndim != 2:
        raise ValueError('Embedding weight must be two-dimensional')
    return weight.index_select(0, indices.reshape(-1)).reshape(*indices.shape, weight.shape[1])


def inference_decompositions():
    import torch
    from torch._decomp import get_decompositions
    table = torch.export.default_decompositions()
    table.update(get_decompositions([torch.ops.aten.native_layer_norm.default,
                                     torch.ops.aten.gelu.default, torch.ops.aten._softmax.default,
                                     torch.ops.aten.addmm.default]))
    table[torch.ops.aten.embedding.default] = embedding_as_index_select
    table[torch.ops.aten.log1p.default] = stable_log1p
    table[torch.ops.aten.mean.dim] = inference_mean
    table[torch.ops.aten.native_layer_norm.default] = inference_layer_norm
    return table


def stable_log1p(x):
    """Compensated log(1+x); keep small inputs and FP32 accumulation intact."""
    import torch
    work=x if x.dtype==torch.float64 else x.float()
    u=1+work
    result=torch.where(u==1,work,torch.log(u)*(work/(u-1)))
    result=torch.where(work==float('inf'),work,result)
    return result.to(x.dtype) if x.is_floating_point() else result


def inference_mean(x,dim=None,keepdim=False,*,dtype=None):
    """Static reduction; avoid unsupported BF16 scalar division in SDK lowering."""
    import math,torch
    dims=tuple(range(x.ndim)) if dim is None or dim==[] else ((dim,) if isinstance(dim,int) else tuple(dim))
    count=math.prod(x.shape[d] for d in dims)
    target=dtype or x.dtype
    work=x.to(torch.float32) if target in (torch.float16,torch.bfloat16) else x.to(target)
    return (work.sum(dims,keepdim=keepdim)*(1/count if count else float('nan'))).to(target)


def inference_layer_norm(x,normalized_shape,weight=None,bias=None,eps=1e-5):
    """Two-pass FP32 variance, avoiding the SDK var_mean shape/low-dtype path."""
    import torch
    dims=tuple(range(x.ndim-len(normalized_shape),x.ndim))
    work=x if x.dtype==torch.float64 else x.float()
    mean=inference_mean(work,dims,True)
    centered=work-mean
    rstd=torch.rsqrt(inference_mean(centered*centered,dims,True)+eps)
    y=centered*rstd
    if weight is not None:y=y*weight.to(work.dtype)
    if bias is not None:y=y+bias.to(work.dtype)
    return y.to(x.dtype),mean.to(x.dtype),rstd.to(x.dtype)


def inference_batch_norm(x, weight, bias, mean, variance, momentum, eps):
    """Stateless eval BatchNorm, with FP32 accumulation for low precision inputs."""
    import torch
    shape = (1, x.shape[1]) + (1,) * (x.ndim - 2)
    value = (x.float() - mean.float().reshape(shape)) * torch.rsqrt(variance.float().reshape(shape) + eps)
    if weight is not None: value = value * weight.float().reshape(shape)
    if bias is not None: value = value + bias.float().reshape(shape)
    return value.to(x.dtype), x.new_empty((0,)), x.new_empty((0,))


def lower_boolean_casts(exported):
    """Numeric -> bool is exactly x != 0, including NaNs and signed zero."""
    import torch
    count=0
    for node in exported.graph.nodes:
        if node.op!='call_function' or node.target!=torch.ops.aten._to_copy.default or node.kwargs.get('dtype')!=torch.bool:continue
        if node.kwargs.get('memory_format') not in (None,torch.preserve_format):continue
        target=node.kwargs.get('device')
        if target is not None and torch.device(target).type!='cpu':continue
        node.target=torch.ops.aten.ne.Scalar;node.args=(node.args[0],0);node.kwargs={};count+=1
    if count:exported.graph.lint();exported.graph_module.recompile()
    return count
