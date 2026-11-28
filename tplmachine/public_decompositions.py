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


def checked_int32_token_ids(indices, vocab_size):
    """Adapt external CPU token IDs to the public embedding input contract."""
    import torch
    if type(vocab_size) is not int or not 0 < vocab_size <= 2**31:
        raise ValueError('invalid vocabulary size for signed int32 indices')
    if (not isinstance(indices, torch.Tensor) or indices.device.type != 'cpu'
            or indices.dtype not in (torch.int32, torch.int64) or indices.layout != torch.strided
            or indices.ndim not in (1, 2) or not indices.numel()):
        raise ValueError('expected nonempty rank-one or rank-two CPU integer token IDs')
    low, high = torch.aminmax(indices)
    if low.item() < 0 or high.item() >= vocab_size:
        raise ValueError('token ID outside vocabulary range')
    return indices.to(torch.int32).contiguous()


def fold_static_frequency_tables(exported):
    """Bind input-independent FP32 arange/floor/power schedules as buffers."""
    import torch
    from torch.fx import Node
    from torch.export.graph_signature import OutputKind

    aten = torch.ops.aten
    if any(spec.kind != OutputKind.USER_OUTPUT for spec in exported.graph_signature.output_specs):
        return None, []
    schedules = []
    for power in exported.graph.nodes:
        if power.target != aten.pow.Scalar or len(power.args) != 2 or power.kwargs:
            continue
        base, tail = power.args
        if type(base) not in (int, float) or not 0 < base <= 1e9:
            continue
        chain = [power]
        for operations in (
            (aten.div.Tensor, aten.div.Scalar),
            (aten.mul.Tensor, aten.mul.Scalar),
            (aten.div.Tensor_mode, aten.div.Scalar_mode, aten.floor_divide.default, aten.floor_divide.Scalar),
        ):
            if (not isinstance(tail, Node) or tail.target not in operations or len(tail.args) != 2
                    or type(tail.args[1]) not in (int, float) or not 0 < tail.args[1] <= 1e9):
                break
            expected_options = ({'rounding_mode': 'floor'} if tail.target in
                                (aten.div.Tensor_mode, aten.div.Scalar_mode) else {})
            if tail.kwargs != expected_options:
                break
            chain.append(tail)
            tail = tail.args[0]
        if (len(chain) != 4 or not isinstance(tail, Node) or tail.target != aten.arange.default
                or len(tail.args) != 1 or type(tail.args[0]) is not int or not 0 < tail.args[0] <= 4096
                or set(tail.kwargs) - {'dtype', 'device', 'pin_memory', 'layout'}
                or tail.kwargs.get('dtype') != torch.float32
                or tail.kwargs.get('device') != torch.device('cpu')
                or tail.kwargs.get('pin_memory') not in (None, False)
                or tail.kwargs.get('layout', torch.strided) != torch.strided):
            continue
        with torch.no_grad():
            table = tail.target(*tail.args, **tail.kwargs)
            for node in reversed(chain[1:]):
                table = node.target(table, node.args[1], **node.kwargs)
            table = power.target(base, table)
        expected = power.meta.get('val')
        if (not isinstance(expected, torch.Tensor) or expected.dtype != table.dtype
                or tuple(expected.shape) != tuple(table.shape) or not torch.isfinite(table).all()):
            continue
        schedules.append((power.name, table))
    if not schedules:
        return None, []
    module = exported.module()
    graph = module.graph
    nodes = {node.name: node for node in graph.nodes}
    folded = []
    for power_name, table in schedules:
        power = nodes[power_name]
        name = f'_tclmachine_frequency_{power_name}'
        if hasattr(module, name):
            raise ValueError(f'frequency buffer already exists: {name}')
        module.register_buffer(name, table)
        with graph.inserting_before(power):
            value = graph.get_attr(name)
            value.meta = dict(power.meta)
        power.replace_all_uses_with(value)
        folded.append(name)
    graph.eliminate_dead_code()
    graph.lint()
    module.recompile()
    return module, folded


def inference_decompositions(preserve_ops=()):
    """Inference table; `preserve_ops` names stay whole (see semantic_ops.CANDIDATES)."""
    import torch
    from torch._decomp import get_decompositions
    from .semantic_ops import resolve
    preserved = resolve(preserve_ops)
    table = torch.export.default_decompositions()
    table.update(get_decompositions([torch.ops.aten.native_layer_norm.default,
                                     torch.ops.aten.gelu.default, torch.ops.aten._softmax.default,
                                     torch.ops.aten.addmm.default]))
    table[torch.ops.aten.embedding.default] = embedding_as_index_select
    table[torch.ops.aten.log1p.default] = stable_log1p
    table[torch.ops.aten.mean.dim] = inference_mean
    table[torch.ops.aten.native_layer_norm.default] = inference_layer_norm
    for op in preserved:
        table.pop(op, None)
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
    """Use exact zero/one codes for boolean casts and boolean-only composition."""
    import torch
    count=0
    for node in exported.graph.nodes:
        if node.op!='call_function':continue
        and_ops=(torch.ops.aten.bitwise_and.Tensor,torch.ops.aten.__and__.Tensor,torch.ops.aten.logical_and.default)
        or_ops=(torch.ops.aten.bitwise_or.Tensor,torch.ops.aten.__or__.Tensor,torch.ops.aten.logical_or.default)
        if node.target in and_ops+or_ops:
            if len(node.args)!=2 or node.kwargs:continue
            values=[getattr(source,'meta',{}).get('val') for source in node.args]
            if not all(isinstance(value,torch.Tensor) and value.dtype==torch.bool for value in values):continue
            # The SDK rejects bool-valued select too; exact FP32 zero/one codes
            # keep predicate composition in its supported numeric select path.
            with exported.graph.inserting_before(node):
                one=exported.graph.call_function(torch.ops.aten.scalar_tensor.default,(1.,),{'dtype':torch.float32,'device':values[0].device})
                zero=exported.graph.call_function(torch.ops.aten.scalar_tensor.default,(0.,),{'dtype':torch.float32,'device':values[0].device})
                one.meta['val']=values[0].new_tensor(1.,dtype=torch.float32)
                zero.meta['val']=values[0].new_tensor(0.,dtype=torch.float32)
                numeric=[]
                for source,value in zip(node.args,values):
                    selected=exported.graph.call_function(torch.ops.aten.where.self,(source,one,zero))
                    selected.meta['val']=value.to(torch.float32);numeric.append(selected)
                operation=torch.ops.aten.mul.Tensor if node.target in and_ops else torch.ops.aten.add.Tensor
                combined=exported.graph.call_function(operation,tuple(numeric))
                combined.meta['val']=operation(numeric[0].meta['val'],numeric[1].meta['val'])
            node.target=torch.ops.aten.ne.Scalar
            node.args=(combined,0);count+=1
            continue
        if node.target in (torch.ops.aten.bitwise_not.default,torch.ops.aten.logical_not.default):
            if len(node.args)!=1 or node.kwargs:continue
            source=node.args[0]
            value=getattr(source,'meta',{}).get('val')
            if not isinstance(value,torch.Tensor) or value.dtype!=torch.bool:continue
            # !(numeric != 0) is numeric == 0, including NaNs and signed zero.
            previous=(source.target is torch.ops.aten.ne.Scalar and len(source.args)==2
                      and source.args[1]==0 and not source.kwargs)
            node.target=torch.ops.aten.eq.Scalar
            node.args=(source.args[0],0) if previous else (source,False)
            if previous and not source.users:exported.graph.erase_node(source)
            count+=1
            continue
        if node.target!=torch.ops.aten._to_copy.default or node.kwargs.get('dtype')!=torch.bool:continue
        if node.kwargs.get('memory_format') not in (None,torch.preserve_format):continue
        target=node.kwargs.get('device')
        if target is not None and torch.device(target).type!='cpu':continue
        node.target=torch.ops.aten.ne.Scalar;node.args=(node.args[0],0);node.kwargs={};count+=1
    if count:exported.graph.lint();exported.graph_module.recompile()
    return count
