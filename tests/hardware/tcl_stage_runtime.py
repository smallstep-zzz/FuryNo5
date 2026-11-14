"""Public compiler/native-FXB helpers for source-proved hardware-only TCL stages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def _write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def _load(root):
    return json.loads((Path(root)/'manifest.json').read_text())


def _source(root,stage):
    source=(Path(root)/stage['source_path']).read_text()
    if hashlib.sha256(source.encode()).hexdigest()!=stage['source_sha256']:
        raise ValueError('immutable stage source changed')
    return source


def _spec(manifest,name,alias,**extra):
    tensor=manifest['tensors'][name]
    return {key:tensor[key] for key in ('shape','stride','dtype')}|{'name':alias}|extra


def compile_stage(root,index):
    """Compile one unchanged stage and verify its official EDF loader ABI."""
    from tplmachine.tcl_compiler import compile_source
    root=Path(root);manifest=_load(root);stage=manifest['stages'][index]
    source=_source(root,stage);records=root/'records';records.mkdir(exist_ok=True)
    record_path=records/f'stage-{index:04d}.json';failure=records/f'{stage["source_sha256"]}.failure.json'
    if failure.exists():raise RuntimeError('retained source-key rejection: '+str(failure))
    base={'inputs':[_spec(manifest,name,f'p{i}',kind='user_input',user_index=i) for i,name in enumerate(stage['inputs'])],
          'outputs':[_spec(manifest,name,f'o{i}') for i,name in enumerate(stage['outputs'])],
          'source_identity':{'kind':'research-generated-tcl-stage','origin_sha256':manifest['source_sha256'],
                             'stage_sha256':stage['source_sha256'],'registration':False},
          'storage_contract':manifest['storage_contract']}
    if stage['execution_kind']=='static_value_preparation':base['source_identity']['operation']='prepared_constant'
    started=time.monotonic()
    try:
        record=compile_source(source,base,artifact_root=root/'artifacts').contract
        _write(record_path,record)
        result={'index':index,'status':'compiled_official_loader_verified','wall_s':time.monotonic()-started,
                'source_sha256':stage['source_sha256'],'edf_sha256':record['edf_sha256'],
                'source_cache_reused':record['source_cache_reused'],'npu_execution':'not_run'}
        import resource
        result['peak_subprocess_rss_bytes']=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024
        _write(records/f'stage-{index:04d}.compile.json',result)
        return result
    except Exception as error:
        _write(failure,{'index':index,'source_sha256':stage['source_sha256'],'status':'compile_rejected',
                        'error_type':type(error).__name__,'error':str(error),'wall_s':time.monotonic()-started,
                        'npu_execution':'not_run','registration':False})
        (records/f'stage-{index:04d}.failure.txt').write_text(traceback.format_exc())
        raise


def available_memory(*,proc_root='/proc',cgroup_root='/sys/fs/cgroup',reclaim_inactive_file=False):
    """Use the minimum of host memory and visible ancestor cgroup headroom."""
    proc=Path(proc_root);base=Path(cgroup_root).resolve();available=None
    for line in (proc/'meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):available=int(line.split()[1])*1024
    if available is None:raise RuntimeError('MemAvailable metadata is unavailable')
    candidates={base}
    membership=proc/'self/cgroup'
    if membership.exists():
        for line in membership.read_text().splitlines():
            if line.startswith('0::'):
                current=(base/line[3:].lstrip('/')).resolve()
                if current.is_relative_to(base) and current.exists():
                    candidates.add(current)
                    candidates.update(parent for parent in current.parents if parent==base or parent.is_relative_to(base))
    for directory in candidates:
        maximum=directory/'memory.max'
        if maximum.exists() and maximum.read_text().strip()!='max':
            limit=int(maximum.read_text());used=int((directory/'memory.current').read_text())
            if reclaim_inactive_file:
                stat=directory/'memory.stat'
                if stat.is_file():
                    inactive=next((int(line.split()[1]) for line in stat.read_text().splitlines()
                                   if line.startswith('inactive_file ')),0)
                    used=max(0,used-inactive)
            available=min(available,max(0,limit-used))
    return available


def compile_remaining(root, *, workers=4, rayon=4, min_available_bytes=40 << 30, reclaim_inactive_file=False):
    """Bound independent compiler subprocesses; never stop an active compiler."""
    if any(type(value) is not int or value<1 for value in (workers,rayon,min_available_bytes)) or workers>4 or rayon>4:
        raise ValueError('stage compilation is bounded to4 workers and4 Rayon threads')
    root=Path(root).resolve();manifest=_load(root);unique={};duplicates=[]
    for stage in manifest['stages']:
        first=unique.setdefault(stage['source_sha256'],stage['index'])
        if first!=stage['index']:duplicates.append((stage['index'],first))
    indices=[index for index in unique.values() if not (root/'records'/f'stage-{index:04d}.json').exists()]
    logs=root/'compile-logs';logs.mkdir(exist_ok=True)

    def one(index):
        while available_memory(reclaim_inactive_file=reclaim_inactive_file)<min_available_bytes:time.sleep(2)
        env=dict(os.environ,RAYON_NUM_THREADS=str(rayon))
        started=time.monotonic()
        with (logs/f'stage-{index:04d}.log').open('wb') as stream:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--phase','one','--root',str(root),
                                   '--index',str(index)],env=env,stdout=stream,stderr=subprocess.STDOUT)
        return {'index':index,'returncode':result.returncode,'wall_s':time.monotonic()-started}

    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(one,indices))
    for index,first in duplicates:
        record=root/'records'/f'stage-{first:04d}.json'
        if record.exists():_write(root/'records'/f'stage-{index:04d}.json',json.loads(record.read_text()))
    complete=all((root/'records'/f'stage-{stage["index"]:04d}.json').exists() for stage in manifest['stages'])
    summary={'status':'all_stages_compiled' if complete else 'stage_rejections','stages':len(manifest['stages']),
             'unique_sources':len(unique),'deduplicated':len(duplicates),'new_compiles':rows,
             'workers':workers,'rayon_threads_per_worker':rayon,'min_available_bytes':min_available_bytes,
             'memory_guard':('minimum host/visible ancestor cgroup headroom with inactive file credit'
                             if reclaim_inactive_file else 'minimum host/visible ancestor cgroup raw headroom; no cache credit'),
             'wall_s':time.monotonic()-started,'compiler_timeout':'none','npu_execution':'not_run'}
    _write(root/'compile-summary.json',summary)
    return summary


def build_plan(root,indices=None):
    """Bind typed stage frontiers directly as resident execution-plan tensors."""
    root=Path(root);manifest=_load(root)
    selected=manifest['stages'] if indices is None else [manifest['stages'][index] for index in indices]
    if not selected:raise ValueError('at least one stage is required')
    inputs=[];available=set();kernels={};steps=[];compatibility=None;compiler_identity=None
    for stage in selected:
        record=json.loads((root/'records'/f'stage-{stage["index"]:04d}.json').read_text())
        if record['graph_metadata']!=_source(root,stage):raise ValueError('compiled stage source differs')
        if compatibility is None:compatibility=record['compatibility'];compiler_identity=record['compiler_identity']
        if record['compatibility']!=compatibility or record['compiler_identity']!=compiler_identity:
            raise ValueError('stage compiler/SDK identities differ')
        for name in stage['inputs']:
            if name not in available:inputs.append(name);available.add(name)
        key=stage['source_sha256'][:24]
        kernel={name:record[name] for name in ('edf_path','edf_sha256','abi','expected_num_fusion')}
        kernel['execution_kind']=stage['execution_kind']
        if key in kernels and kernels[key]!=kernel:raise ValueError('source-key stage artifact differs')
        kernels[key]=kernel
        steps.append({'kernel':key,'inputs':stage['inputs'],'outputs':stage['outputs']})
        available.update(stage['outputs'])
    if indices is None and inputs!=manifest['inputs']:raise ValueError('full plan requires an unavailable frontier input')
    outputs=manifest['outputs'] if indices is None else selected[-1]['outputs']
    if not set(outputs)<=available:raise ValueError('plan output is unavailable')
    used=set(inputs)|set(outputs)|{name for stage in selected for name in stage['outputs']}
    tensors={name:{key:manifest['tensors'][name][key] for key in ('shape','stride','dtype')}|
             {'kind':'user_input' if name in inputs else 'intermediate'} for name in manifest['tensors'] if name in used}
    return {'schema':'tclmachine.execution-plan.v1',
            'source_metadata':{'architecture':'GeneratedTclStages','scope':'small unregistered hardware probe'},
            'source_identity':{'kind':'research-generated-tcl-stages','origin_sha256':manifest['source_sha256'],
                               'registration':False,'intermediates':'device-resident dense values'},
            'compatibility':compatibility,'compiler_identity':compiler_identity,
            'device_config':{'fusion':8,'mesh':'single'},'tensors':tensors,'kernels':kernels,
            'entries':{'forward':{'inputs':inputs,'outputs':outputs,'state_updates':{},'steps':steps}}}


def package(root,path,indices=None):
    from tplmachine.fxb_export.execution_fxb import export_execution_plan
    plan=build_plan(root,indices)
    export_execution_plan(plan,Path(path))
    _write(Path(path).with_suffix('.plan.json'),plan)
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('one','remaining','package'),required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--rayon',type=int,default=4)
    args=parser.parse_args()
    if args.phase=='one':result=compile_stage(args.root,args.index)
    elif args.phase=='remaining':result=compile_remaining(args.root,workers=args.workers,rayon=args.rayon)
    else:
        if args.out is None:parser.error('--out is required for package')
        plan=package(args.root,args.out);result={'status':'packaged_not_executed','steps':len(plan['entries']['forward']['steps'])}
    print(json.dumps(result),flush=True)
