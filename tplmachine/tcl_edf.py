"""Genuine single-contraction EDF export using existing public TCL rules and tcc."""
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import re
import subprocess
import tempfile


def export_single_aten(exported, user_inputs, *, config=None, target_npu='renegade',
                       enable_cache=False, artifact_root=None, edf_loader=None, abi_reader=None):
    import torch
    import furiosa.tcl as tcl
    from .aten import lower_aten_node
    from .edf_export import EDFExport, EDFExportError, bind_exported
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
    pointwise=target in ('aten.add.Tensor','aten.relu.default')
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
                or weight.dtype!=torch.bfloat16 or indices.dtype!=torch.int32
                or weight.ndim!=2 or indices.ndim not in (1,2)
                or (target=='aten.index_select.default' and indices.ndim!=1)
                or not weight.is_contiguous() or not indices.is_contiguous()):
            raise EDFExportError('EDF_RULE_GAP','embedding requires contiguous BF16[V,D] weight and 1D/2D int32 indices; no implicit cast')
        result=last.meta.get('val');expected=tuple(indices.shape)+(weight.shape[1],)
        if not isinstance(result,torch.Tensor) or tuple(result.shape)!=expected or result.dtype!=torch.bfloat16:
            raise EDFExportError('EDF_RULE_GAP','embedding output metadata differs from gather contract')
        from .tcl_embedding import embedding_1d,embedding_2d
        kernel=embedding_1d if indices.ndim==1 else embedding_2d
        dimensions={'V':weight.shape[0],'D':weight.shape[1]}
        dimensions.update({'I':indices.shape[0]} if indices.ndim==1 else {'B':indices.shape[0],'T':indices.shape[1]})
        rule='bf16_embedding_i32_v1'
        input_constraints=[{'input':operands[1].name,'kind':'integer_range','minimum':0,'maximum_exclusive':weight.shape[0]}]
    elif pointwise:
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
    compiler_version=subprocess.check_output(['furiosa-tcc','--version'],text=True,timeout=15).strip()
    identity=re.search(r'furiosa-compiler\s+(\S+)\s+\(([^)]+)\)',compiler_version)
    if not identity:raise EDFExportError('COMPILER_IDENTITY_UNKNOWN',compiler_version[:300])
    with tempfile.TemporaryDirectory(prefix='tclmachine-edf-') as directory:
        path=Path(directory);(path/'source.tc').write_text(source)
        command=['furiosa-tcc','--target-npu','renegade-8pe','--no-compiler-cache','--output',str(path/'model.edf'),str(path/'source.tc')]
        with (path/'compile.log').open('wb') as log:
            completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,
                                     env=dict(os.environ,RAYON_NUM_THREADS=os.environ.get('RAYON_NUM_THREADS','5')))
        if completed.returncode:
            with (path/'compile.log').open('rb') as log:
                log.seek(max(0,log.seek(0,2)-1800));message=log.read().decode(errors='replace')
            raise EDFExportError('TCL_COMPILE_FAILED',message)
        raw=(path/'model.edf').read_bytes()
    if edf_loader is None:
        import furiosa.torch as sdk
        sdk.set_fusion(8);sdk.set_mesh_kind(sdk.MeshKind.Single())
        edf_loader=sdk.ir.Runnable.from_serialized_edf
    runnable=edf_loader(raw)
    abi={'inputs':[str(x) for x in runnable.input_dram_shapes],
         'outputs':[str(x) for x in runnable.output_dram_shapes],
         'arity_verified':True,'logical_to_physical_metadata':'unknown'}
    ordered=[bindings[name] for name in names]
    if len(abi['inputs'])!=len(ordered) or len(abi['outputs'])!=1 or runnable.expected_num_fusion!=8:
        raise EDFExportError('ABI_ARITY_MISMATCH',f"EDF inputs={len(abi['inputs'])}/{len(ordered)}, outputs={len(abi['outputs'])}/1, fusion={runnable.expected_num_fusion}/8")
    if abi_reader is not None:
        physical=abi_reader(runnable)
        for direction,specs in (('inputs',ordered),('outputs',plan.contract['outputs'])):
            if physical.get(direction)!=[{k:s[k] for k in ('shape','dtype','stride')} for s in specs]:
                raise EDFExportError('ABI_METADATA_MISMATCH',direction)
        abi['logical_to_physical_metadata']='verified_by_explicit_reader'
    contract=plan.contract|{'inputs':ordered,'edf_sha256':sha256(raw).hexdigest(),'edf_bytes':len(raw),
        'abi':abi,'compatibility':{p:version(p) for p in ('torch','furiosa-torch','furiosa-tcc')},
        'target_npu':'renegade-8pe','compiler_config':None,'compiler_api':'furiosa-tcc/public-TCL',
        'compiler_identity':{'version':identity[1],'revision':identity[2]},
        'graph_metadata':source,'tcl_rule':rule,'expected_num_fusion':8,'input_constraints':input_constraints,
        'validation':{'external_weight_variation':'not_tested'},'compilation':'completed',
        'runtime_device_loaded':False,'cache_enabled':False}
    result=EDFExport(raw,contract);result.contract=contract|result.retain(artifact_root)
    return result
