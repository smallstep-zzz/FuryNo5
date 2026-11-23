"""Shared inference decompositions; preserve native opmath and final rounding."""


def rms_reference(value, normalized_shape, weight=None, eps=None):
    # PyTorch 2.10 layer_norm.cpp rms_norm_composite: affine precedes the final cast.
    import torch
    axes=tuple(range(value.ndim-1,value.ndim-len(normalized_shape)-1,-1))
    x=value.float()
    inv=(x.pow(2).mean(axes,keepdim=True)+(torch.finfo(torch.float32).eps if eps is None else eps)).rsqrt()
    result=x*inv
    if weight is not None:result=result*weight
    return result.to(value.dtype)


def meshgrid_reference(tensors, *, indexing='ij'):
    # The stock refs path emits prims.broadcast_in_dim, which export cannot functionalize.
    if indexing not in ('ij','xy') or not tensors:raise ValueError('meshgrid requires ij/xy and inputs')
    order=list(range(len(tensors)))
    if indexing=='xy' and len(order)>1:order[0],order[1]=order[1],order[0]
    shape=[tensors[i].numel() for i in order]
    outputs=[]
    for i,value in enumerate(tensors):
        view=[1]*len(shape);view[order.index(i)]=value.numel()
        outputs.append(value.reshape(view).expand(shape))
    return outputs


def normalize_composite_inference(exported):
    import math
    import torch
    aten=torch.ops.aten
    from .functional_update_normalization import update_decompositions
    table=update_decompositions(exported)
    nodes=[n for n in exported.graph.nodes if n.op=='call_function']
    if any(n.target==aten.meshgrid.indexing for n in nodes):
        table[aten.meshgrid.indexing]=meshgrid_reference
    norms=[n for n in nodes if n.target==aten.rms_norm.default]
    def qualified(node):
        if node.kwargs or not 2<=len(node.args)<=4:return False
        value=node.args[0].meta.get('val');shape=node.args[1]
        eps=node.args[3] if len(node.args)>3 else None
        return (isinstance(value,torch.Tensor) and value.device.type=='cpu' and value.dtype in (torch.float32,torch.bfloat16)
                and value.is_contiguous() and isinstance(shape,(tuple,list)) and len(shape)>0
                and all(type(x) is int and x>0 for x in shape) and tuple(shape)==tuple(value.shape[-len(shape):])
                and (eps is None or type(eps) in (int,float) and math.isfinite(eps) and eps>=0))
    if norms and all(qualified(n) for n in norms):table[aten.rms_norm.default]=rms_reference
    return exported.run_decompositions(table) if table else exported
