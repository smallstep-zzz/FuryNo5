"""Compile trusted public TCL source to genuine EDF and retain its ABI contract.

Semantic owners provide ordered input/output bindings. This helper neither
discovers operators nor runs an NPU program; it verifies the official EDF loader.
"""
from hashlib import sha256
from importlib.metadata import version
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .io import canonical, digest, write_json


_FLAGS = ('--target-npu', 'renegade-8pe', '--no-compiler-cache')
_MAX_METADATA = 16 << 20
_MAX_SEED_RECORDS = 4096
_DERIVED_FIELDS = frozenset({
    'edf_sha256', 'edf_bytes', 'abi', 'compatibility', 'target_npu', 'compiler_config',
    'compiler_api', 'compiler_identity', 'graph_metadata', 'expected_num_fusion',
    'input_constraints', 'validation', 'compilation', 'runtime_device_loaded', 'cache_enabled',
    'source_cache_reused', 'source_cache_key', 'source_cache_base_sha256',
    'compiler_version_text', 'compiler_command_flags'})


def _read_metadata(path, limit=_MAX_METADATA):
    """Read bounded optional cache metadata; stale/incomplete records are misses."""
    raw = b''
    try:
        if path.is_symlink():return None, 0
        with path.open('rb') as stream:
            if os.fstat(stream.fileno()).st_size > limit:return None, 0
            raw = stream.read(limit)
        value = json.loads(raw)
        canonical(value)
        return (value if isinstance(value, dict) else None), len(raw)
    except (FileNotFoundError, ValueError, UnicodeError):
        return None, len(raw)


def _cached_artifact(root, artifact_id, record, source, base, context, expected_sha=None):
    from .edf_export import EDFExportError
    if (not isinstance(artifact_id, str) or not re.fullmatch('[0-9a-f]{64}', artifact_id)
            or not isinstance(record, dict) or record.get('graph_metadata') != source
            or any(k not in record for k in base)):
        return None
    try:
        # Legacy records contain package versions and compiler version/revision;
        # new records additionally pin the full CLI text and exact command flags.
        if (record.get('source_cache_base_sha256', digest(base)) != digest(base)
                or set(record) - _DERIVED_FIELDS != set(base) - _DERIVED_FIELDS
                or canonical({k:record[k] for k in base}) != canonical(base)
                or any(canonical(record.get(k)) != canonical(v) for k,v in context.items()
                       if k in record or k not in ('compiler_version_text', 'compiler_command_flags'))):
            return None
    except (TypeError, ValueError):return None
    checksum = record.get('edf_sha256');size = record.get('edf_bytes')
    if (not isinstance(checksum, str) or not re.fullmatch('[0-9a-f]{64}', checksum)
            or type(size) is not int or size < 1 or not isinstance(record.get('abi'), dict)):
        return None
    directory = root / 'edf' / artifact_id
    if directory.is_symlink():return None
    if digest(record) != artifact_id or (expected_sha is not None and checksum != expected_sha):
        raise EDFExportError('TCL_SOURCE_CACHE_CORRUPT', 'retained TCL contract checksum changed')
    path = directory / 'model.edf'
    try:
        if path.is_symlink() or path.stat().st_size != size:
            raise EDFExportError('TCL_SOURCE_CACHE_CORRUPT', 'retained TCL EDF size changed')
        raw = path.read_bytes()
    except FileNotFoundError:return None
    if sha256(raw).hexdigest() != checksum:
        raise EDFExportError('TCL_SOURCE_CACHE_CORRUPT', 'retained TCL EDF checksum changed')
    retained = {'artifact_id':artifact_id, 'artifact_owner':'TCLMachine',
                'edf_path':str(path.resolve()),
                'contract_path':str((directory / 'contract.json').resolve())}
    return raw, record | retained


def _source_cache_lookup(root, receipt, source, base, context):
    index, _ = _read_metadata(receipt)
    if index and index.get('schema') == 'tclmachine.tcl-source-cache.v1':
        artifact_id = index.get('artifact_id')
        checksum = index.get('edf_sha256')
        if (isinstance(artifact_id, str) and re.fullmatch('[0-9a-f]{64}', artifact_id)
                and isinstance(checksum, str) and re.fullmatch('[0-9a-f]{64}', checksum)):
            record, _ = _read_metadata(root / 'edf' / artifact_id / 'contract.json')
            found = _cached_artifact(root, artifact_id, record, source, base, context,
                                     checksum)
            if found is not None:return found
    # Old typed engine keys can seed the source index from immutable metadata.
    remaining = _MAX_METADATA
    try:entries = os.scandir(root / 'edf')
    except FileNotFoundError:return None
    with entries:
        for count, entry in enumerate(entries):
            if count >= _MAX_SEED_RECORDS or remaining <= 0:break
            if not entry.is_dir(follow_symlinks=False) or not re.fullmatch('[0-9a-f]{64}', entry.name):continue
            record, consumed = _read_metadata(Path(entry.path) / 'contract.json', remaining)
            remaining -= consumed
            found = _cached_artifact(root, entry.name, record, source, base, context)
            if found is not None:return found
    return None


def _verify_abi(raw, ordered, outputs, edf_loader, abi_reader, expected=None):
    from .edf_export import EDFExportError
    if edf_loader is None:
        import furiosa.torch as sdk
        sdk.set_fusion(8)
        sdk.set_mesh_kind(sdk.MeshKind.Single())
        edf_loader = sdk.ir.Runnable.from_serialized_edf
    runnable = edf_loader(raw)
    abi = {'inputs': [str(x) for x in runnable.input_dram_shapes],
           'outputs': [str(x) for x in runnable.output_dram_shapes],
           'arity_verified': True, 'logical_to_physical_metadata': 'unknown'}
    if (len(abi['inputs']) != len(ordered) or len(abi['outputs']) != len(outputs)
            or runnable.expected_num_fusion != 8):
        raise EDFExportError('ABI_ARITY_MISMATCH',
            f"EDF inputs={len(abi['inputs'])}/{len(ordered)}, outputs={len(abi['outputs'])}/{len(outputs)}, fusion={runnable.expected_num_fusion}/8")
    if expected is not None and any(abi[k] != expected.get(k) for k in ('inputs', 'outputs')):
        raise EDFExportError('ABI_METADATA_MISMATCH', 'retained TCL EDF ABI changed')
    if abi_reader is not None:
        physical = abi_reader(runnable)
        for direction, specs in (('inputs', ordered), ('outputs', outputs)):
            if physical.get(direction) != [{k: spec[k] for k in ('shape', 'dtype', 'stride')}
                                           for spec in specs]:
                raise EDFExportError('ABI_METADATA_MISMATCH', direction)
        abi['logical_to_physical_metadata'] = 'verified_by_explicit_reader'
    return abi


def _retain_source(result, root):
    try:return result.retain(root)
    except FileNotFoundError:
        # A stale, partially removed artifact is a miss. Restore only absent
        # derived files, exclusively; retain() still rejects any changed bytes.
        directory = root / 'edf' / digest(result.contract)
        if directory.is_symlink() or not directory.is_dir():raise
        files = {'model.edf':result.edf_bytes,
                 'contract.json':(json.dumps(result.contract, indent=2) + '\n').encode()}
        for name, raw in files.items():
            target = directory / name
            if target.exists():continue
            with tempfile.NamedTemporaryFile(dir=directory, prefix='.source-repair-') as staged:
                staged.write(raw);staged.flush();os.fsync(staged.fileno())
                try:os.link(staged.name, target)
                except FileExistsError:pass
        return result.retain(root)


def compile_source(source, base_contract, *, artifact_root=None, edf_loader=None,
                   abi_reader=None):
    """Return EDFExport for exact public TCL, with SDK compiler cache disabled.

    ``base_contract`` supplies ordered ``inputs``/``outputs`` and the semantic
    ``source_identity``. Extra owner fields, including input constraints, survive.
    Exact source reuse is independent of typed engine keys. Injectable loaders/
    readers bypass this durable cache and remain trusted adapters, not evidence.
    """
    from .edf_export import EDFExport, EDFExportError
    if (not isinstance(source, str) or not source.strip()
            or not isinstance(base_contract, dict)
            or not isinstance(base_contract.get('inputs'), list)
            or not isinstance(base_contract.get('outputs'), list)
            or not base_contract['outputs']
            or not isinstance(base_contract.get('source_identity'), dict)):
        raise EDFExportError('TCL_SOURCE_CONTRACT_INVALID',
                             'trusted source and ordered inputs/outputs/source_identity are required')
    ordered = base_contract['inputs']
    outputs = base_contract['outputs']
    compiler_version = subprocess.check_output(
        ['furiosa-tcc', '--version'], text=True, timeout=15).strip()
    identity = re.search(r'furiosa-compiler\s+(\S+)\s+\(([^)]+)\)', compiler_version)
    if not identity:
        raise EDFExportError('COMPILER_IDENTITY_UNKNOWN', compiler_version[:300])
    context = {
        'compatibility': {package: version(package) for package in ('torch', 'furiosa-torch', 'furiosa-tcc')},
        'target_npu': 'renegade-8pe', 'compiler_config': None,
        'compiler_api': 'furiosa-tcc/public-TCL',
        'compiler_identity': {'version': identity[1], 'revision': identity[2]},
        'compiler_version_text':compiler_version, 'compiler_command_flags':list(_FLAGS),
        'expected_num_fusion': 8, 'compilation': 'completed',
        'runtime_device_loaded': False, 'cache_enabled': False}
    cached = edf_loader is None and abi_reader is None
    root = Path(artifact_root or os.environ.get('TCLMACHINE_ARTIFACT_ROOT',
                Path.home() / '.local/share/tclmachine/artifacts'))
    with ExitStack() as stack:
        key = None
        if cached:
            try:key = digest({'schema':'tclmachine.tcl-source-cache.v1', 'source':source,
                              'base_contract':base_contract, 'context':context, 'mesh':'single'})
            except (TypeError, ValueError) as exc:
                raise EDFExportError('TCL_SOURCE_CONTRACT_INVALID', 'source contract must be strict JSON metadata') from exc
            index = root / 'tcl-source-index';index.mkdir(parents=True, exist_ok=True)
            receipt = index / (key + '.json')
            lock = stack.enter_context((index / (key + '.lock')).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX)
            found = _source_cache_lookup(root, receipt, source, base_contract, context)
            if found is not None:
                raw, contract = found
                abi = _verify_abi(raw, ordered, outputs, None, None, contract['abi'])
                result = EDFExport(raw, contract | {'abi':abi, 'source_cache_reused':True, 'source_cache_key':key})
                write_json(receipt, {'schema':'tclmachine.tcl-source-cache.v1',
                    'artifact_id':contract['artifact_id'], 'edf_sha256':contract['edf_sha256']})
                return result
        with tempfile.TemporaryDirectory(prefix='tclmachine-edf-') as directory:
            path = Path(directory)
            (path / 'source.tc').write_text(source)
            command = ['furiosa-tcc', *_FLAGS, '--output', str(path / 'model.edf'), str(path / 'source.tc')]
            with (path / 'compile.log').open('wb') as log:
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, RAYON_NUM_THREADS=os.environ.get('RAYON_NUM_THREADS', '5')))
            if completed.returncode:
                with (path / 'compile.log').open('rb') as log:
                    log.seek(max(0, log.seek(0, 2) - 1800))
                    message = log.read().decode(errors='replace')
                raise EDFExportError('TCL_COMPILE_FAILED', message)
            raw = (path / 'model.edf').read_bytes()
        abi = _verify_abi(raw, ordered, outputs, edf_loader, abi_reader)
        contract = base_contract | context | {
            'edf_sha256':sha256(raw).hexdigest(), 'edf_bytes':len(raw), 'abi':abi,
            'graph_metadata':source, 'input_constraints':base_contract.get('input_constraints', []),
            'validation':{'external_weight_variation':'not_tested'}, 'source_cache_reused':False}
        if key is not None:
            contract['source_cache_key'] = key
            contract['source_cache_base_sha256'] = digest(base_contract)
        result = EDFExport(raw, contract)
        result.contract = contract | _retain_source(result, root)
        if cached:
            write_json(receipt, {'schema':'tclmachine.tcl-source-cache.v1',
                'artifact_id':result.contract['artifact_id'], 'edf_sha256':contract['edf_sha256']})
        return result
