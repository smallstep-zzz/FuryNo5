"""Refine only rejected generated LayerNorm stages at static F32 bitcast edges."""
import argparse
import hashlib
import json
from pathlib import Path

from tcl_stage_runtime import _source, _write, compile_remaining, package
from tcl_stages import parse_generated_tcl, partition_tcl, validate_partition, write_stages


def prepare(old, root):
    from fxbex.native_fxb import validate_native
    from tplmachine.accurate_layer_norm import build_accurate_layer_norm

    old_manifest=json.loads((old/'manifest.json').read_text())
    source=build_accurate_layer_norm((1,16,384)).dsl
    if hashlib.sha256(source.encode()).hexdigest()!=old_manifest['source_sha256']:
        raise ValueError('LayerNorm source changed')
    statements=parse_generated_tcl(source)['statements']
    old_stages=old_manifest['stages'];by_interval={};repairs=[]
    cuts={stage['stop'] for stage in old_stages[:-1]}
    for stage in old_stages:
        start,stop=stage['start'],stage['stop']
        record=old/'records'/f"stage-{stage['index']:04d}.json"
        if record.is_file():
            by_interval[start,stop]=(stage,record);continue
        failure=json.loads((old/'records'/f"{stage['source_sha256']}.failure.json").read_text())
        if 'Compilation failed: No producer for ' not in failure['error']:
            raise ValueError('unrecognized compiler rejection')
        definitions={stmt['name']:stmt for stmt in statements[start:stop]}
        candidates=[start+i for i,stmt in enumerate(statements[start:stop])
                    if 've.exec(%0 as_i)' in stmt['raw'] and len(stmt['deps'])==1
                    and stmt['deps'][0] in definitions
                    and ']/f32 = full(' in definitions[stmt['deps'][0]]['raw']]
        if len(candidates)!=1 or not start<candidates[0]<stop:
            raise ValueError('expected one internal static F32 reinterpret edge')
        cuts.add(candidates[0]);repairs.append({'old_index':stage['index'],'cut':candidates[0]})
    if not repairs:raise ValueError('no rejected source stages to refine')
    plan=partition_tcl(source,**old_manifest['bounds'],required_cuts=cuts)
    proof=validate_partition(source,plan);manifest=write_stages(plan,root)
    (root/'records').mkdir()
    reused=[]
    for stage in manifest['stages']:
        interval=stage['start'],stage['stop']
        if interval not in by_interval:continue
        original,record=by_interval[interval];contract=json.loads(record.read_text())
        for key in ('inputs','outputs','source_sha256','execution_kind'):
            if original[key]!=stage[key]:raise ValueError('reused stage binding changed')
        if _source(old,original)!=_source(root,stage) or contract['graph_metadata']!=_source(root,stage):
            raise ValueError('reused stage source changed')
        if hashlib.sha256(Path(contract['edf_path']).read_bytes()).hexdigest()!=contract['edf_sha256']:
            raise ValueError('reused stage EDF changed')
        for name in stage['inputs']+stage['outputs']:
            if old_manifest['tensors'][name]!=manifest['tensors'][name]:
                raise ValueError('reused stage typed ABI changed')
        _write(root/'records'/f"stage-{stage['index']:04d}.json",contract)
        reused.append({'old_index':original['index'],'new_index':stage['index'],
                       'source_sha256':stage['source_sha256'],'edf_sha256':contract['edf_sha256']})
    if len(reused)!=len(by_interval):raise ValueError('refinement changed an unaffected stage interval')
    _write(root/'refinement-proof.json',{'proof':proof,'repairs':repairs,'reused':reused})
    compiled=compile_remaining(root,workers=4,rayon=2)
    if compiled['status']!='all_stages_compiled':raise RuntimeError('refined stage compilation rejected')
    package(root,root/'model.fxb')
    native=validate_native(root/'model.fxb',verify_official=True)
    summary={'status':'prepared_native_fxb_cpu_only','stages':len(manifest['stages']),
             'native_format_version':native['format_version'],'unchanged_stages_reused':len(reused),
             'rejected_stages_refined':len(repairs),'new_compiles':len(compiled['new_compiles']),
             'fxb_sha256':hashlib.sha256((root/'model.fxb').read_bytes()).hexdigest(),
             'compiler_timeout':'none','npu_execution':'not_run','registration':False}
    _write(root/'prepare-summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--old',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();prepare(args.old,args.out)
