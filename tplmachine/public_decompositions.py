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
    return table
