"""Compile trusted public TCL source to genuine EDF and retain its ABI contract.

Semantic owners provide ordered input/output bindings. This helper neither
discovers operators nor runs an NPU program; it verifies the official EDF loader.
"""
from hashlib import sha256
from importlib.metadata import version
import os
from pathlib import Path
import re
import subprocess
import tempfile


def compile_source(source, base_contract, *, artifact_root=None, edf_loader=None,
                   abi_reader=None):
    """Return EDFExport for a trusted static TCL region, uncached RNGD fusion8.

    ``base_contract`` supplies ordered ``inputs``/``outputs`` and the semantic
    ``source_identity``. Extra owner fields, including input constraints, survive.
    Injectable loaders/readers are trusted adapters, never execution evidence.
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
    with tempfile.TemporaryDirectory(prefix='tclmachine-edf-') as directory:
        path = Path(directory)
        (path / 'source.tc').write_text(source)
        command = ['furiosa-tcc', '--target-npu', 'renegade-8pe', '--no-compiler-cache',
                   '--output', str(path / 'model.edf'), str(path / 'source.tc')]
        with (path / 'compile.log').open('wb') as log:
            completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, RAYON_NUM_THREADS=os.environ.get('RAYON_NUM_THREADS', '5')))
        if completed.returncode:
            with (path / 'compile.log').open('rb') as log:
                log.seek(max(0, log.seek(0, 2) - 1800))
                message = log.read().decode(errors='replace')
            raise EDFExportError('TCL_COMPILE_FAILED', message)
        raw = (path / 'model.edf').read_bytes()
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
    if abi_reader is not None:
        physical = abi_reader(runnable)
        for direction, specs in (('inputs', ordered), ('outputs', outputs)):
            if physical.get(direction) != [{k: spec[k] for k in ('shape', 'dtype', 'stride')}
                                           for spec in specs]:
                raise EDFExportError('ABI_METADATA_MISMATCH', direction)
        abi['logical_to_physical_metadata'] = 'verified_by_explicit_reader'
    contract = base_contract | {
        'edf_sha256': sha256(raw).hexdigest(), 'edf_bytes': len(raw), 'abi': abi,
        'compatibility': {package: version(package)
                          for package in ('torch', 'furiosa-torch', 'furiosa-tcc')},
        'target_npu': 'renegade-8pe', 'compiler_config': None,
        'compiler_api': 'furiosa-tcc/public-TCL',
        'compiler_identity': {'version': identity[1], 'revision': identity[2]},
        'graph_metadata': source, 'expected_num_fusion': 8,
        'input_constraints': base_contract.get('input_constraints', []),
        'validation': {'external_weight_variation': 'not_tested'},
        'compilation': 'completed', 'runtime_device_loaded': False, 'cache_enabled': False}
    result = EDFExport(raw, contract)
    result.contract = contract | result.retain(artifact_root)
    return result
