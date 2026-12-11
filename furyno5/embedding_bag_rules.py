"""Normalize one checked unweighted sum bag to the existing lookup/reduction rules."""


def lower_single_embedding_bag(exported):
    import operator
    import torch
    from torch.export.graph_signature import InputKind,TensorArgument

    from .proposal_selection import _arguments

    aten=torch.ops.aten
    graph=exported.graph
    inputs={spec.arg.name for spec in exported.graph_signature.input_specs
            if spec.kind==InputKind.USER_INPUT and isinstance(spec.arg,TensorArgument)}
    offsets=set()
    defaults={'scale_grad_by_freq':False,'mode':0,'sparse':False,'per_sample_weights':None,
              'include_last_offset':False,'padding_idx':-1}
    fields=('weight','indices','offsets',*defaults)
    for node in tuple(graph.nodes):
        if node.target!=aten._embedding_bag.default or not node.users:continue
        try:
            table,index,offset,*attrs=_arguments(node,fields,defaults)
            if attrs!=list(defaults.values()) or not all(isinstance(x,torch.fx.Node) for x in (table,index,offset)):
                continue
            w,i,o=(x.meta['val'] for x in (table,index,offset))
            if (offset.name not in inputs or set(offset.users)!={node} or offset.op!='placeholder'
                    or index.name not in inputs or index.op!='placeholder' or set(index.users)!={node}
                    or not all(isinstance(t,torch.Tensor) and t.is_contiguous() for t in (w,i,o))
                    or w.ndim!=2 or w.dtype not in (torch.float32,torch.bfloat16)
                    or i.dtype not in (torch.int32,torch.int64) or i.dtype!=o.dtype
                    or i.ndim!=1 or i.numel() not in (1,2) or tuple(o.shape)!=(1,)
                    or any(type(n) is not int or n<=0 for n in (*w.shape,*i.shape))):
                continue
            projections=list(node.users)
            if any(user.target is not operator.getitem or len(user.args)!=2 or user.args[0] is not node
                   or type(user.args[1]) is not int or not 0<=user.args[1]<=3 for user in projections):
                continue
            shapes=[(1,w.shape[1]),(0,),(1,),(1,)]
            # Capture can expose offset2bag even when CPU eager returns it
            # empty. Resolve the one-bag ABI using synthetic zero data.
            if w.shape[1]>65536:continue
            with torch._subclasses.fake_tensor.unset_fake_temporarily():
                dummy=torch.zeros((1,w.shape[1]),dtype=w.dtype,device='cpu')
                positions=torch.zeros(i.shape,dtype=i.dtype,device='cpu')
                origin=torch.zeros((1,),dtype=o.dtype,device='cpu')
                auxiliary=aten._embedding_bag.default(dummy,positions,origin)[1]
            shapes[1]=tuple(auxiliary.shape)
            if shapes[1] not in ((0,),tuple(i.shape)) or auxiliary.dtype!=i.dtype or bool(auxiliary.any()):continue
            if any(not isinstance(t:=user.meta.get('val'),torch.Tensor)
                   or ((tuple(t.shape) not in ((0,),tuple(i.shape))) if user.args[1]==1
                       else tuple(t.shape)!=shapes[user.args[1]])
                   or t.dtype!=(w.dtype if user.args[1]==0 else i.dtype)
                   or (user.args[1]!=0 and any(v.op!='output' for v in user.users)) for user in projections):
                continue
        except (KeyError,TypeError,ValueError,RuntimeError):
            continue
        with graph.inserting_before(node):
            lookup=graph.call_function(aten.embedding.default,(table,index))
            lookup.meta['val']=aten.embedding.default(w,i)
        for user in projections:
            position=user.args[1]
            if position==0:
                user.target=aten.sum.dim_IntList
                user.args=(lookup,[0],True)
            else:
                user.target=aten.empty.memory_format if not shapes[position][0] else aten.zeros.default
                user.args=(list(shapes[position]),)
                user.kwargs={'dtype':i.dtype}
                user.meta['val']=user.meta['val'].new_empty(shapes[position])
        graph.erase_node(node)
        offsets.add(offset.name)
    if offsets:
        graph.lint()
        exported.graph_module.recompile()
    return offsets
