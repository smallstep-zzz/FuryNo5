"""BuildBundle creation; FXBEX owns archive construction and loading."""
from pathlib import Path
from .io import read_json,write_json,digest,InputError,file_digest
import hashlib


def build_bundle(source,acceptance,*,selection=None):
    source=Path(source)
    if (source/'build_bundle.json').exists():raise InputError('preserve existing BuildBundle; use a fresh source directory')
    if any(p.is_symlink() for p in source.rglob('*')):raise InputError('bundle source symlinks forbidden')
    from tplmachine.fxb_export.buildbundle import prepare_source
    prepare_source(source)
    manifest=read_json(source/'manifest.json')
    files={str(p.relative_to(source)):file_digest(p) for p in sorted(source.rglob('*'))
           if p.is_file() and str(p.relative_to(source)) not in ('build_bundle.json','manifest.json')}
    semantics={k:manifest.get(k) for k in ('model','runtime','compatibility','io_contract','memory','state_contract')}
    content_id=digest({'files':files,'manifest':digest(semantics)})
    bundle={'schema':'tplmachine.build-bundle.v1','status':'validated' if acceptance.get('fresh_process_reload') else 'compiled_unvalidated',
            'content':files,'manifest_semantics_sha256':digest(semantics),'content_id':content_id,
            'acceptance':dict(acceptance,content_id=content_id),'selection':selection}
    write_json(source/'build_bundle.json',bundle)
    return bundle

def package(source,output):
    from fxbex.buildbundle import validate
    from tplmachine.fxb_export.package import build
    validate(source,read_json(Path(source)/'manifest.json'))
    return build(source,output,standalone=True)
