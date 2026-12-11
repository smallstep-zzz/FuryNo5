"""Genuine supported-region EDF export using existing public TCL rules and tcc."""


def export_single_aten(exported, user_inputs, *, config=None, target_npu='renegade',
                       enable_cache=False, artifact_root=None, edf_loader=None, abi_reader=None):
    import torch
    import furiosa.tcl as tcl
    from .aten import lower_aten_node
    from .edf_export import EDFExportError, bind_exported
    from .tcl_compiler import compile_source
    if config is not None or enable_cache or target_npu not in ('renegade','renegade-8pe'):
        raise EDFExportError('TCL_EXPORT_CONFIG_UNSUPPORTED','tcc route requires default config, uncached RNGD fusion8')
    plan=bind_exported(exported,tuple(user_inputs))
    if any(x.requires_grad for x in plan.runtime_args):
        raise EDFExportError('AUTOGRAD_UNSUPPORTED','freeze inference weights and inputs before export')
    nodes=[n for n in exported.graph.nodes if n.op=='call_function']
    fused=(len(nodes)==2 and str(nodes[0].target)=='aten.linear.default' and str(nodes[1].target)=='aten.relu.default'
           and tuple(nodes[0].users)==(nodes[1],) and nodes[1].args==(nodes[0],))
    if len(nodes)!=1 and not fused:
        raise EDFExportError('EDF_RULE_GAP','public TCL route requires one supported region; multi-region graphs use export_model')
    node=nodes[0];last=nodes[-1];target=str(node.target)
    from .pointwise_rules import TARGETS,build_pointwise,legacy_pointwise,pointwise_attributes,pointwise_request
    pointwise=target in TARGETS
    embedding=target in ('aten.embedding.default','aten.index_select.default')
    candidate=None if pointwise or embedding else lower_aten_node(node)
    if candidate is not None and candidate.kind not in ('mm','linear','bmm','batch_linear'):
        raise EDFExportError('EDF_RULE_GAP','unqualified contraction region')
    if embedding:
        if target=='aten.embedding.default':
            if (len(node.args)<2 or len(node.args)>5 or set(node.kwargs)-{'padding_idx','scale_grad_by_freq','sparse'}):
                raise EDFExportError('EDF_RULE_GAP','embedding requires static forward attributes')
            attrs=dict(zip(('padding_idx','scale_grad_by_freq','sparse'),node.args[2:]));attrs.update(node.kwargs)
            if ('padding_idx' in attrs and type(attrs['padding_idx']) is not int) or any(type(attrs[k]) is not bool for k in ('scale_grad_by_freq','sparse') if k in attrs):
                raise EDFExportError('EDF_RULE_GAP','embedding attributes must be static integers/booleans')
            # These attributes affect backward only; this route already forbids gradients.
            operands=list(node.args[:2])
        else:
            if len(node.args)!=3 or node.args[1]!=0 or node.kwargs:
                raise EDFExportError('EDF_RULE_GAP','index_select EDF route supports static axis0 only')
            operands=[node.args[0],node.args[2]]
    elif pointwise:operands,_=pointwise_request(node)
    else:operands=[x for x in node.args if x is not None]
    names=[x.name for x in operands if isinstance(x,torch.fx.Node)]
    bindings={s['name']:s for s in plan.contract['inputs']}
    output=next(n for n in exported.graph.nodes if n.op=='output')
    if (len(names)!=len(operands) or len(set(names))!=len(names) or set(names)!=set(bindings)
            or list(output.args[0])!=[last]):
        raise EDFExportError('EDF_BINDING_GAP','all operands and the single output must bind directly without aliases')
    input_constraints=[]
    if embedding:
        weight,indices=(x.meta.get('val') for x in operands)
        if (not isinstance(weight,torch.Tensor) or not isinstance(indices,torch.Tensor)
                or weight.dtype not in (torch.bfloat16,torch.float32) or indices.dtype!=torch.int32
                or weight.ndim!=2 or indices.ndim not in (1,2)
                or (target=='aten.index_select.default' and indices.ndim!=1)
                or not weight.is_contiguous() or not indices.is_contiguous()):
            raise EDFExportError('EDF_RULE_GAP','embedding requires contiguous BF16/FP32[V,D] weight and 1D/2D int32 indices; no implicit cast')
        result=last.meta.get('val');expected=tuple(indices.shape)+(weight.shape[1],)
        if not isinstance(result,torch.Tensor) or tuple(result.shape)!=expected or result.dtype!=weight.dtype:
            raise EDFExportError('EDF_RULE_GAP','embedding output metadata differs from gather contract')
        from .tcl_embedding import embedding_1d,embedding_2d,embedding_fp32_1d,embedding_fp32_2d
        kernels=(embedding_fp32_1d,embedding_fp32_2d) if weight.dtype==torch.float32 else (embedding_1d,embedding_2d)
        kernel=kernels[indices.ndim-1]
        dimensions={'V':weight.shape[0],'D':weight.shape[1]}
        dimensions.update({'I':indices.shape[0]} if indices.ndim==1 else {'B':indices.shape[0],'T':indices.shape[1]})
        rule='fp32_embedding_i32_v1' if weight.dtype==torch.float32 else 'bf16_embedding_i32_v1'
        input_constraints=[{'input':operands[1].name,'kind':'integer_range','minimum':0,'maximum_exclusive':weight.shape[0]}]
    elif pointwise:
        if not legacy_pointwise(target,operands):
            from .edf_export import _tensor
            specs=[_tensor(v.meta['val'],v.name) for v in operands]
            program=build_pointwise(TARGETS[target],specs,pointwise_request(node)[1])
            result=last.meta['val']
            if tuple(result.shape)!=program.shape or str(result.dtype).removeprefix('torch.')!=program.dtype:
                raise EDFExportError('EDF_RULE_GAP','pointwise PyTorch output contract differs')
            base_contract=plan.contract|{'inputs':[bindings[name] for name in names],
                'tcl_rule':'typed_broadcast_pointwise_v1','input_constraints':[]}
            return compile_source(program.dsl,base_contract,artifact_root=artifact_root,
                edf_loader=edf_loader,abi_reader=abi_reader)
        if node.kwargs and node.kwargs!={'alpha':1}:raise EDFExportError('EDF_RULE_GAP','unqualified pointwise attributes')
        from .aten import tensor_spec
        specs=[tensor_spec(x.meta['val']) for x in operands]
        if (any(len(x.shape) not in (2,3) for x in specs)
                or (target=='aten.add.Tensor' and (len(specs)!=2 or specs[0].shape!=specs[1].shape))):
            raise EDFExportError('EDF_RULE_GAP','pointwise route requires same-shape BF16 2D/3D tensors')
        from .tcl_pointwise import add,relu,add_3d,relu_3d
        shape=specs[0].shape
        kernel=(add if target=='aten.add.Tensor' else relu) if len(shape)==2 else (add_3d if target=='aten.add.Tensor' else relu_3d)
        dimensions={'M':shape[-2],'N':shape[-1]}
        if len(shape)==3:dimensions['B']=shape[0]
        rule='bf16_pointwise_'+target
    elif fused:
        from .tcl_pointwise import linear_relu,linear_bias_relu,batch_linear_relu,batch_linear_bias_relu
        shape=candidate.inputs[0].shape
        kernel=(linear_bias_relu if len(operands)==3 else linear_relu) if len(shape)==2 else (batch_linear_bias_relu if len(operands)==3 else batch_linear_relu)
        dimensions={'M':shape[-2],'K':shape[-1],'N':candidate.output_shape[-1]}
        if len(shape)==3:dimensions['B']=shape[0]
        rule='bf16_linear_relu'
    elif candidate.kind=='mm':
        from .aten_kernels import mm as kernel
    elif candidate.kind=='bmm':
        from .aten_kernels import bmm as kernel
    elif candidate.kind=='batch_linear':
        if len(operands)==3:
            from .aten_kernels import batch_linear_bias as kernel
        else:
            from .aten_kernels import batch_linear as kernel
    elif len(operands)==3:
        from .research.tcl_linear import linear_bias as kernel
    else:
        from .aten_kernels import linear as kernel
    if not pointwise and not fused and not embedding:
        shape=candidate.inputs[0].shape;dimensions={'M':shape[-2],'K':shape[-1],'N':candidate.output_shape[-1]};rule=candidate.rule_id
        if len(shape)==3:dimensions['B']=shape[0]
    specialized=tcl.specialize_kernel(kernel,dimensions)
    source=(specialized if isinstance(specialized,tcl.Kernel) else tcl.Kernel.from_edsl(specialized)).dsl
    ordered=[bindings[name] for name in names]
    base_contract=plan.contract|{'inputs':ordered,'tcl_rule':rule,'input_constraints':input_constraints}
    return compile_source(source,base_contract,artifact_root=artifact_root,
                          edf_loader=edf_loader,abi_reader=abi_reader)
