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
    if len(nodes)!=1:
        raise EDFExportError('EDF_RULE_GAP','installed native EDF exporter unavailable; public TCL route requires one supported contraction')
    node=nodes[0];candidate=lower_aten_node(node)
    if candidate.kind not in ('mm','linear'):
        raise EDFExportError('EDF_RULE_GAP','this EDF route is qualified only for 2D mm/linear')
    operands=[x for x in node.args if x is not None]
    names=[x.name for x in operands if isinstance(x,torch.fx.Node)]
    bindings={s['name']:s for s in plan.contract['inputs']}
    output=next(n for n in exported.graph.nodes if n.op=='output')
    if (len(names)!=len(operands) or len(set(names))!=len(names) or set(names)!=set(bindings)
            or list(output.args[0])!=[node]):
        raise EDFExportError('EDF_BINDING_GAP','all operands and the single output must bind directly without aliases')
    if candidate.kind=='mm':
        from .aten_kernels import mm as kernel
    elif len(operands)==3:
        from .research.tcl_linear import linear_bias as kernel
    else:
        from .aten_kernels import linear as kernel
    shape=candidate.inputs[0].shape
    specialized=tcl.specialize_kernel(kernel,{'M':shape[0],'K':shape[1],'N':candidate.output_shape[1]})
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
        'graph_metadata':source,'tcl_rule':candidate.rule_id,'expected_num_fusion':8,
        'validation':{'external_weight_variation':'not_tested'},'compilation':'completed',
        'runtime_device_loaded':False,'cache_enabled':False}
    result=EDFExport(raw,contract);result.contract=contract|result.retain(artifact_root)
    return result
