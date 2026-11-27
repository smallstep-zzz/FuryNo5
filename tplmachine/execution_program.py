"""Compose named functional calls over shared weights and borrowed device state.

Follows the public furiosa-opt-models Module contract. This is an EDF/Torch
adapter, not a binary bridge to the preview Rust engine's HbmBuffer cache.
"""
from dataclasses import dataclass
import json
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class Program:
    entries: dict


def export_program(entries, output, *, source_metadata=None, artifact_root=None, compile_workers=4):
    from .execution_plan import export_model
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    output=Path(output).absolute()
    if output.suffix not in ('.fxbx', '.fxb'):raise ValueError('program output must end in .fxbx or .fxb')
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    if not isinstance(entries,dict) or not entries or any(not isinstance(k,str) or not k or len(k)>64 for k in entries):
        raise ValueError('program needs named entry specifications')
    work=output.parent/(output.name+'.program');work.mkdir(parents=True,exist_ok=False)
    program=Program(entries)
    metadata={'architecture':type(program).__module__+'.'+type(program).__qualname__,**dict(source_metadata or {})}
    merged=None;tensor_map={};kernel_map={};calls={};weight_targets={};bindings={};sources={};reports={};inspection_parts=[]
    for number,(name,spec) in enumerate(entries.items()):
        if not isinstance(spec,dict) or not {'model','example_inputs'}<=set(spec) or set(spec)-{'model','example_inputs','state_inputs','state_updates','user_output_indices'}:
            raise ValueError('entry needs a model, tensor inputs and explicit optional state/output bindings')
        model=spec['model']
        state=model.state_dict if isinstance(getattr(model,'state_dict',None),dict) else model.state_dict(keep_vars=True)
        for target,value in state.items():
            if target in weight_targets and weight_targets[target] is not value:
                raise ValueError('entries must share the same tensor object for external target: '+target)
            weight_targets[target]=value
        report=export_model(model,tuple(spec['example_inputs']),work/f'entry-{number:03d}.fxb',
            source_metadata={'architecture':type(model).__module__+'.'+type(model).__qualname__},
            artifact_root=artifact_root,compile_workers=compile_workers,
            **{k:spec[k] for k in ('state_inputs','state_updates','user_output_indices') if k in spec})
        plan=json.loads(Path(report['plan']).read_text());reports[name]={k:report[k] for k in ('regions','unique_kernels','reused_kernels','timings_s')}
        if merged is None:merged={k:plan[k] for k in ('schema','compatibility','compiler_identity','device_config')}
        elif any(merged[k]!=plan[k] for k in ('compatibility','compiler_identity','device_config')):
            raise ValueError('program entries have incompatible compiler/SDK/device contracts')
        rename={};kernel_names={}
        for original,tensor in plan['tensors'].items():
            if tensor['kind']=='state':key='state:'+original
            elif tensor['kind'] in ('parameter','buffer'):
                target=tensor['target']
                if target not in bindings:bindings[target]='weight:'+str(len(bindings))
                key=bindings[target]
            else:key=f'entry{number}:'+original
            if key in tensor_map and tensor_map[key]!=tensor:raise ValueError('shared tensor contracts differ: '+key)
            tensor_map[key]=tensor;rename[original]=key
        for original,kernel in plan['kernels'].items():
            identity={k:kernel[k] for k in ('edf_sha256','abi','expected_num_fusion')}
            identity['execution_kind']=kernel.get('execution_kind','npu_compute')
            key=sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
            kernel_map.setdefault(key,kernel);kernel_names[original]=key
        call=plan['entries']['forward']
        calls[name]={'inputs':[rename[k] for k in call['inputs']],
            'outputs':[rename[k] for k in call['outputs']],
            'state_updates':{rename[k]:rename[v] for k,v in call['state_updates'].items()},
            'steps':[{'kernel':kernel_names[s['kernel']],'inputs':[rename[k] for k in s['inputs']],
                      'outputs':[rename[k] for k in s['outputs']]} for s in call['steps']]}
        sources[name]=plan['source_identity']
        inspection_parts.append((name,report['output'],rename,kernel_names))
    merged.update(source_metadata=metadata,source_identity={'kind':'named-functional-program','entries':sources},
        tensors=tensor_map,kernels=kernel_map,entries=calls)
    (work/'execution-plan.json').write_text(json.dumps(merged,indent=2))
    package=export_execution_plan(merged,output)
    from .inspector.mapping import retain_program_mapping
    retain_program_mapping(output,merged,inspection_parts)
    result={'status':'built_not_runtime_validated','output':str(output),'plan':str(work/'execution-plan.json'),
        'entries':reports,'unique_kernels':len(kernel_map),'shared_state_slots':sum(t['kind']=='state' for t in tensor_map.values()),
        'weights_included':False,'package':package}
    (work/'result.json').write_text(json.dumps(result,indent=2));return result
