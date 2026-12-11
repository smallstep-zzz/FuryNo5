"""Closed stateless regions. Official compiler owns hardware fusion/scheduling."""
from .io import InputError


def packed_mlp_region(hidden,intermediate,*,blocks=2):
    if any(type(v)!=int or v<1 for v in (hidden,intermediate)) or type(blocks)!=int or blocks not in (1,2):
        raise InputError('positive static widths and one/two blocks required')
    import torch
    import torch.nn.functional as F
    class Region(torch.nn.Module):
        def forward(self,x,*weights):
            if len(weights)!=2*blocks:raise InputError('packed gate/up and down weights required per block')
            for i in range(blocks):
                v=F.linear(x,weights[2*i]);g,u=v[...,:intermediate],v[...,intermediate:]
                x=F.linear(F.silu(g.float()).to(g.dtype)*u,weights[2*i+1])
            return x
    return Region()
