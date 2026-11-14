"""Assemble an EDF export with a native graph contract."""
from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile
from typing import Protocol

from fxbex.graph_fxb import GraphFXBError, _bindings, _bytes, _file_sha, _registration, _sha
from .native_fxb import build_native


class NativeContractProvider(Protocol):
    def provide(self, *, model_metadata: Mapping, edf_export: Mapping) -> Mapping:
        """Return manifest, kernel_name, bucket, member, source, model_metadata_sha256.

        Providers are trusted host code responsible for obtaining the real model
        fingerprint and registering this EDF through a supported native producer.
        """


class OfficialNativeContractProvider:
    def provide(self, *, model_metadata, edf_export):
        raise GraphFXBError(
            'EXPORT_BRIDGE_GAP: the inspected official SDK exposes build_fxb(model_path, ...) '
            'but no public custom-graph manifest/fingerprint registration API. Supply an '
            'authentic NativeContractProvider; arbitrary model metadata cannot replace it.')


@dataclass
class ExistingNativeContract:
    """Explicit host-supplied native contract; never derived from a model name."""
    manifest: dict
    model_metadata: dict
    kernel_name: str
    bucket: dict
    member: str
    source: dict
    device_config: dict | None = None

    def provide(self, *, model_metadata, edf_export):
        if _sha(model_metadata) != _sha(self.model_metadata):
            raise GraphFXBError('Native contract belongs to different model metadata')
        return {'manifest': self.manifest, 'kernel_name': self.kernel_name,
                'bucket': self.bucket, 'member': self.member, 'source': self.source,
                'device_config': self.device_config,
                'model_metadata_sha256': _sha(self.model_metadata)}


def export_graph(edf_export, output, *, model_metadata, contract_provider=None,
                 verify_official=True):
    """Assemble an EDF export with an automatic static or supplied native contract."""
    if edf_export.get('input_constraints'):
        raise GraphFXBError('Input value constraints require the canonical execution-plan consumer')
    # Resolve before staging: an absent public native bridge must not emit a fake FXB.
    if contract_provider is None:
        from .static_graph_contract import StaticGraphContractProvider
        provider=StaticGraphContractProvider()
    else:provider=contract_provider
    contract = provider.provide(model_metadata=model_metadata, edf_export=edf_export)
    contract = json.loads(_bytes(contract))
    metadata = json.loads(_bytes(model_metadata))
    manifest, kernel = _registration(contract, metadata)
    inputs, outputs, abi = (edf_export.get(key) for key in ('inputs', 'outputs', 'abi'))
    _bindings(inputs, outputs, abi)
    source = Path(edf_export['edf_path'])
    if source.is_symlink() or not source.is_file() or source.suffix != '.edf':
        raise GraphFXBError('Expected a genuine compiled .edf file')
    digest = _file_sha(source)
    if digest != edf_export.get('edf_sha256'):
        raise GraphFXBError('Exported EDF checksum mismatch')
    plan = json.loads(_bytes({
        'schema': 'fxbex.graph-plan.v1', 'model_metadata': metadata,
        'model_metadata_sha256': _sha(metadata), 'native_manifest_sha256': _sha(manifest),
        'kernel': kernel, 'edf_sha256': digest, 'inputs': inputs, 'outputs': outputs,
        'abi': abi, 'compatibility': edf_export.get('compatibility', {}),
        'device_config': contract.get('device_config'),
        'expected_num_fusion': edf_export.get('expected_num_fusion'),
        'validation': edf_export.get('validation', {}),
        'target_npu': edf_export.get('target_npu'),
        'compiler_config': edf_export.get('compiler_config'),
        'output_tree_spec': edf_export.get('output_tree_spec'),
        'source_identity': edf_export.get('source_identity', {}),
        'graph_metadata': edf_export.get('graph_metadata', {}),
        'native_contract_source': contract['source']}))
    with tempfile.TemporaryDirectory(prefix='fxbex-graph-') as temporary:
        root = Path(temporary)
        (root / 'manifest.json').write_bytes(_bytes(manifest))
        destination = root / kernel['file']
        destination.parent.mkdir(parents=True)
        shutil.copyfile(source, destination)
        if _file_sha(destination) != digest:
            raise GraphFXBError('EDF changed during staging')
        report = build_native(root, output, verify_official=verify_official,
                              producer_metadata={'graph_plan': plan, 'graph_plan_sha256': _sha(plan)})
    report['graph_plan'] = plan
    report['gates']['graph_plan'] = 'passed'
    return report
