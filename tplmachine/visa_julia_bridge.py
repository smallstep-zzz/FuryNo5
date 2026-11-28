"""Cut the published Julia-1 embedding and package its explicit vISA replacement."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_STORED, ZipFile

from .io import InputError, file_digest, write_json


SOURCE_SHA256 = '769747c36fbcccb01fbeac2666ae00b351aa9304385200a48555c13a92d8a996'
SOURCE_PLAN_SHA256 = '24cd0dfe0ca77c04eab35858f2cf4079be81e54ba235b2c8cebb4df20b937c15'
SOURCE_REVISION = '9c4e0c5870f7841fb74a23033eab723b3fea7bd7'
EMBEDDING_TABLE_SHA256 = 'ee42309d272d90c1a067b0b08e3260ed9b7739451d31c6873bd085b094ce27a6'
TAIL = 'julia.fxbx'
MERGED = TAIL + '.merged'
CONTRACT = 'visa/julia-bridge.json'
RUNNER = 'visa/fury-visa-gather'


def _archive_json(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _cut_tail(root):
    from fxbex.execution_fxb import read_execution_plan, validate_execution_plan
    from fxbex.native_fxb import PRODUCER_MEMBER

    original = root/TAIL
    plan = read_execution_plan(original)
    if hashlib.sha256(_archive_json(plan)).hexdigest() != SOURCE_PLAN_SHA256:
        raise InputError('Unexpected published Julia-1 execution plan')
    if set(plan['entries']) != {'forward'}:
        raise InputError('The Julia bridge requires exactly one forward entry')
    forward = plan['entries']['forward']
    if forward['state_updates'] or forward['inputs'] != ['ids', 'attention', 'positions', 'keep', 'qtype']:
        raise InputError('Unexpected published Julia-1 entry ABI')
    first, *remaining = forward['steps']
    table, ids = first['inputs']
    binding = plan['tensors']
    table_spec = binding[table]
    if (ids != 'ids' or first['outputs'] != ['embedding']
            or first.get('scope') != 'model.encoder.embeddings.tok_embeddings'
            or (table_spec['kind'], table_spec['dtype'], table_spec['shape']) != ('parameter', 'bfloat16', [256000, 384])
            or (binding[ids]['dtype'], binding[ids]['shape']) != ('int32', [1, 40])
            or binding['embedding'] != {
                'dtype': 'bfloat16', 'kind': 'intermediate', 'shape': [1, 40, 384], 'stride': [15360, 384, 1]}
            or any({table, ids} & set(step['inputs']) or step['kernel'] == first['kernel'] for step in remaining)
            or {table, ids} & set(forward['outputs'])):
        raise InputError('The embedding cut is not an isolated published dataflow boundary')
    groups_root = root/MERGED
    merged = json.loads((groups_root/'manifest.json').read_bytes())
    if merged['execution_plan_sha256'] != SOURCE_PLAN_SHA256 or set(merged['entries']) != {'forward'}:
        raise InputError('Unexpected published merged Runnables')
    original_groups = merged['entries']['forward']
    cut, *keep = original_groups
    if not cut['steps'] or cut['steps'][0] != 0 or any(0 in row['steps'] for row in keep):
        raise InputError('Cannot isolate the published embedding from its merged Runnable')

    before = {key: row['member'] for key, row in plan['kernels'].items()}
    del plan['kernels'][first['kernel']], binding[table], binding[ids]
    binding['embedding']['kind'] = 'user_input'
    forward['inputs'][0] = 'embedding'
    forward['steps'] = remaining
    for index, key in enumerate(sorted(plan['kernels'])):
        plan['kernels'][key]['member'] = f'edfs/kernel-{index:04d}.edf'
    plan = validate_execution_plan(plan, archived=True)
    digest = hashlib.sha256(_archive_json(plan)).hexdigest()
    merged['entries']['forward'] = [{**row, 'steps': [step-1 for step in row['steps']]} for row in keep]
    merged['fallback_live_steps'] = sorted({step-1 for step in merged.get('fallback_live_steps', []) if step}
                                           | {step-1 for step in cut['steps'] if step})
    merged['execution_plan_sha256'] = digest

    # Every surviving EDF and merged Runnable is copied unchanged. Only manifest indices move.
    new_tail = root/'julianew.fxbx'
    with ZipFile(original) as source, ZipFile(new_tail, 'x', compression=ZIP_STORED) as tail:
        native = json.loads(source.read('manifest.json'))
        native['model']['fxbx_execution_fingerprint'] = digest
        native['kernels'] = {key: [{'bucket': {'tokenwise': {'input_size': 1}}, 'file': row['member']}]
                             for key, row in plan['kernels'].items()}
        producer = json.loads(source.read(PRODUCER_MEMBER))
        producer['execution_plan'], producer['execution_plan_sha256'] = plan, digest
        tail.writestr('manifest.json', _archive_json(native))
        tail.writestr(PRODUCER_MEMBER, _archive_json(producer))
        for key, row in plan['kernels'].items():
            tail.writestr(row['member'], source.read(before[key]))
        extra = plan['source_metadata']['checkpoint'].get('package_tensors')
        if extra:
            tail.writestr(extra['member'], source.read(extra['member']))
    if read_execution_plan(new_tail) != plan:
        raise InputError('Repacked tail plan changed during creation')
    new_tail.replace(original)
    (groups_root/'manifest.json').write_bytes(_archive_json(merged))
    referenced = {row['member'] for row in keep}
    if cut['member'] not in referenced:
        (groups_root/cut['member']).unlink()
    return {
        'source_plan_sha256': SOURCE_PLAN_SHA256, 'tail_plan_sha256': digest,
        'tail_sha256': file_digest(original), 'tcl_steps': len(remaining), 'merged_groups': len(keep),
        'source_embedding_kernel': first['kernel'], 'embedding_weight': table_spec,
        'source_checkpoint': plan['source_metadata']['checkpoint'],
        'tail_tensor_dtypes': dict(sorted(Counter(row['dtype'] for row in plan['tensors'].values()).items())),
    }


def build(source, runner, output, *, runner_sha256):
    from fxbex.package import extract
    from .fxb_export.package import build as assemble
    from .visa_package import VisaGemmAdapter

    source, runner = Path(source).resolve(strict=True), Path(runner).resolve(strict=True)
    if file_digest(source) != SOURCE_SHA256:
        raise InputError('Only the reviewed published Julia-1 archive is accepted')
    if file_digest(runner) != runner_sha256:
        raise InputError('vISA embedding runner checksum differs from the requested digest')
    VisaGemmAdapter.check_runner(runner)
    with extract(source) as root:
        report = _cut_tail(root)
        source_impl = Path(__file__).with_name('visa_julia_adapter.py')
        shutil.copyfile(source_impl, root/'python/julia_rngd/visa_adapter.py')
        runner_member = root/RUNNER
        runner_member.parent.mkdir()
        shutil.copyfile(runner, runner_member)
        if file_digest(runner_member) != runner_sha256:
            raise InputError('vISA runner changed during packaging')
        report.update(schema='furyno5.visa-julia-bridge.v1', incumbent_sha256=SOURCE_SHA256,
                      runner_sha256=runner_sha256, visa_steps=1, cpu_model_fallback=False,
                      embedding_table_sha256=EMBEDDING_TABLE_SHA256,
                      device_residency='sequential_per_request',
                      handoff='BF16 host transfer from vISA to TCL runtime',
                      numerical_profile={'input_shape': [1, 40], 'embedding_shape': [1, 40, 384]})
        worker = Path(__file__).with_name('visa_julia_tail_worker.py')
        shutil.copyfile(worker, root/'visa/julia_tail_worker.py')
        write_json(root/CONTRACT, report)
        manifest = json.loads((root/'manifest.json').read_bytes())
        if manifest['model']['revision'] != SOURCE_REVISION:
            raise InputError('Unexpected Julia-1 revision')
        manifest['runtime']['bundled_python']['entrypoint'] = 'julia_rngd.visa_adapter:HandoffAdapter'
        manifest['runtime']['route'] = 'experimental_visa_tcl_device_handoff'
        manifest['release_version'] += '-visa-handoff'
        write_json(root/'manifest.json', manifest)
        write_json(root/'execution_plan.json', {
            'format': 'furyno5.visa-julia-bridge.v1',
            'steps': [{'backend': 'visa', 'image': RUNNER, 'operator': 'aten.embedding.default'},
                      {'backend': 'tcl_edf', 'artifact': TAIL, 'steps': report['tcl_steps']}],
        })
        artifact = assemble(root, output)
    return {**report, 'artifact': str(artifact), 'artifact_sha256': file_digest(artifact)}


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    parser.add_argument('runner')
    parser.add_argument('output')
    parser.add_argument('--runner-sha256', required=True)
    values = parser.parse_args(args)
    print(json.dumps(build(values.source, values.runner, values.output, runner_sha256=values.runner_sha256),
                     indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
