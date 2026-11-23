"""Expose value-preserving update boundaries before independent EDF compilation."""


def select_scatter_reference(value, source, dim, index):
    import torch
    dim %= value.ndim
    extent=value.shape[dim]
    index %= extent
    parts=[]
    # A clone resets slice offsets and packs inner-axis views at the EDF boundary.
    if index:parts.append(torch.narrow(value,dim,0,index).clone(memory_format=torch.contiguous_format))
    parts.append(source.unsqueeze(dim))
    if index+1<extent:parts.append(torch.narrow(value,dim,index+1,extent-index-1).clone(memory_format=torch.contiguous_format))
    return torch.cat(parts,dim)


def update_decompositions(exported):
    import torch
    from .functional_updates import build_functional_update, functional_update_request
    target=torch.ops.aten.select_scatter.default
    nodes=[n for n in exported.graph.nodes if n.op=='call_function' and n.target==target]
    for node in nodes:
        try:
            inputs,attrs=functional_update_request(node)
            values=[n.meta.get('val') for n in inputs]
            if any(not isinstance(v,torch.Tensor) or v.device.type!='cpu' for v in values):return {}
            specs=[{'shape':list(v.shape),'stride':list(v.stride()),'dtype':str(v.dtype).removeprefix('torch.')} for v in values]
            build_functional_update('select_scatter',specs,attrs)
        except (AttributeError,KeyError,TypeError,ValueError):return {}
    # run_decompositions applies an overload globally: qualify every occurrence.
    return {target:select_scatter_reference} if nodes else {}
