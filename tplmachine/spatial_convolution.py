"""Public Torch spatial packing for unsupported static, ungrouped Conv2d paths."""

def convolution_as_matmul(x,weight,bias,stride,padding,dilation,transposed,output_padding,groups):
    import torch
    import torch.nn.functional as F
    if x.ndim!=4 or groups!=1 or transposed or tuple(dilation)!=(1,1) or any(output_padding):
        raise NotImplementedError('spatial route requires ordinary ungrouped 2D convolution')
    n,c,h,w=x.shape;out,channels,kh,kw=weight.shape
    if channels!=c:raise ValueError('convolution channel contract differs')
    oh=(h+2*padding[0]-kh)//stride[0]+1;ow=(w+2*padding[1]-kw)//stride[1]+1
    padded=F.pad(x,(padding[1],padding[1],padding[0],padding[0]))
    columns=[]
    for i in range(kh):
        for j in range(kw):
            tile=padded[:,:,i:i+oh*stride[0]:stride[0],j:j+ow*stride[1]:stride[1]]
            columns.append(tile.permute(0,2,3,1).reshape(n*oh*ow,c))
    packed=torch.cat(columns,dim=1)
    filters=weight.permute(0,2,3,1).reshape(out,-1)
    return F.linear(packed,filters,bias).reshape(n,oh,ow,out).permute(0,3,1,2).contiguous()


def max_pool_values(x,kernel,stride,padding,dilation,ceil_mode):
    """Diagnostic candidate only: SDK 2026.4 rejects its nonzero padding."""
    import torch
    import torch.nn.functional as F
    if ceil_mode or tuple(dilation)!=(1,1):raise NotImplementedError('pool route requires floor mode and dilation1')
    stride=stride or kernel
    h=(x.shape[-2]+2*padding[0]-kernel[0])//stride[0]+1
    w=(x.shape[-1]+2*padding[1]-kernel[1])//stride[1]+1
    padded=F.pad(x,(padding[1],padding[1],padding[0],padding[0]),value=float('-inf'))
    result=None
    for i in range(kernel[0]):
        for j in range(kernel[1]):
            tile=padded[:,:,i:i+h*stride[0]:stride[0],j:j+w*stride[1]:stride[1]]
            result=tile if result is None else torch.maximum(result,tile)
    return result.contiguous()


def lower_spatial_convolutions(exported,inputs,decompositions):
    """Re-export only eligible Conv2d nodes; leave all other operations unchanged."""
    import torch
    module=exported.module();count=0
    for node in module.graph.nodes:
        if node.op!='call_function' or node.target!=torch.ops.aten.convolution.default:continue
        x,weight,bias,stride,padding,dilation,transposed,output_padding,groups=node.args
        value=x.meta.get('val')
        if (value is not None and value.ndim==4 and groups==1 and not transposed
                and tuple(dilation)==(1,1) and not any(output_padding)):
            node.target=convolution_as_matmul;count+=1
    if not count:raise NotImplementedError('no eligible static Conv2d graph')
    module.graph.lint();module.recompile()
    return torch.export.export(module,tuple(inputs),strict=False).run_decompositions(decompositions),count
