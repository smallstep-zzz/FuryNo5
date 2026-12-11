"""Write a validated multi-kernel execution contract and its EDFs."""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

from fxbex import native_fxb as consumer
from fxbex.execution_fxb import ExecutionPlanError, validate_execution_plan
from fxbex.graph_fxb import _bytes, _sha, _file_sha
from .native_fxb import build_native


def export_execution_plan(plan, output, *, verify_official=True, extra_members=None, merged_groups=()):
    """Package a producer's qualified tensor plan; do not discover/compile kernels."""
    if not hasattr(consumer, 'MAX_EXECUTION_PLAN_SIZE') and len(_bytes(plan)) > consumer.MAX_JSON_SIZE:
        raise ExecutionPlanError('Execution plan exceeds 4 MiB; use fxbX with extended execution plan support')
    plan=validate_execution_plan(plan)
    staged_plan=json.loads(_bytes(plan));paths={}
    for index,(name,kernel) in enumerate(staged_plan['kernels'].items()):
        source=Path(kernel.pop('edf_path'))
        if source.is_symlink() or not source.is_file() or source.suffix!='.edf' or _file_sha(source)!=kernel['edf_sha256']:
            raise ExecutionPlanError('Expected unchanged genuine EDF producer artifact')
        member=f'edfs/kernel-{index:04d}.edf';kernel['member']=member;paths[member]=(source,kernel['edf_sha256'])
    validate_execution_plan(staged_plan,archived=True)
    fingerprint=_sha(staged_plan)
    merged_count = 0
    if merged_groups:
        from .merged_regions import embedded_members
        members, merged_count = embedded_members(staged_plan, merged_groups)
        if set(extra_members or {}).intersection(members):
            raise ExecutionPlanError('Duplicate merged Runnable package member')
        extra_members = (extra_members or {}) | members
    manifest={'format_version':2,'uuid':str(uuid4()),'created_at':datetime.now(timezone.utc).isoformat(),
        'versions':{'furiosa_compiler':plan['compiler_identity']},
        'model':{'architecture':plan['source_metadata']['architecture'],'fxbx_execution_fingerprint':fingerprint},
        'parallel_config':{'tensor_parallel_size':8,'pipeline_parallel_size':1},'kernels':{}}
    for name,kernel in staged_plan['kernels'].items():
        manifest['kernels'][name]=[{'bucket':{'tokenwise':{'input_size':1}},'file':kernel['member']}]
    output=Path(output).absolute()
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fxbx-execution-',dir=output.parent) as directory:
        root=Path(directory);(root/'manifest.json').write_bytes(_bytes(manifest))
        for member,(source,expected) in paths.items():
            target=root/member;target.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(source,target)
            if _file_sha(target)!=expected:
                raise ExecutionPlanError('EDF changed during staging')
        result=build_native(root,output,verify_official=verify_official,
            producer_metadata={'execution_plan':staged_plan,'execution_plan_sha256':fingerprint,
                               'official_llm_dispatch':False,'explicit_consumer_required':True},extra_members=extra_members)
    result['gates']['execution_plan']='passed'
    if merged_groups:result['merged_regions']=merged_count
    from ..fragmentation_review import review_fragmentation
    result['fragmentation_review']=review_fragmentation(
        execution_plan_steps=sum(len(entry['steps']) for entry in staged_plan['entries'].values()),
        unique_edfs=len(staged_plan['kernels']), merged_groups=merged_count, runtime_calls=None)
    return result
