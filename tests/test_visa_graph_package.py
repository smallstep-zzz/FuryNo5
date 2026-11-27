import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from tplmachine.io import file_digest, write_json
from tplmachine.visa_graph_package import build_package


def test_graph_package_exposes_steps_and_verifies_their_artifacts(tmp_path):
    pytest.importorskip('fxbex')
    paths = {
        'project/target/release/fury-visa-graph': b'test runner',
        'project/src/kernel_0.rs': b'test source',
        'compiled/registry/kernel_0.bin': b'test image',
        'weights/w.bf16': bytes(512),
    }
    for name, data in paths.items():
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    write_json(tmp_path/'plan.json', {
        'schema': 'furyno5.visa-graph.v1', 'inputs': ['x'], 'outputs': ['y'],
        'values': {name: {'shape': [16, 16], 'source': source}
                   for name, source in [('x', 'input'), ('w', 'constant'), ('y', 'kernel')]},
        'steps': [{'id': 'kernel_0', 'inputs': ['x', 'w'], 'output': 'y', 'release': []}],
    })
    write_json(tmp_path/'build.json', {
        'schema': 'furyno5.visa-graph-build.v1', 'status': 'linked_not_executed',
        'generated': {'kernels': [{'step': 'kernel_0', 'entry': 'probe::run', 'image': 'kernel_0.bin'}]},
        'sources': {name: file_digest(tmp_path/name)
                    for name in ['plan.json', 'weights/w.bf16', 'project/src/kernel_0.rs']},
        'compiled_files': {name: file_digest(tmp_path/name)
                           for name in ['project/target/release/fury-visa-graph', 'compiled/registry/kernel_0.bin']},
    })
    package = Path(build_package(tmp_path, tmp_path/'graph.fxbx')['path'])
    with ZipFile(package) as archive:
        steps = json.loads(archive.read('execution_plan.json'))['steps']
        assert archive.read(steps[0]['artifact']) == b'test image'
        assert archive.read('visa/source/kernel_0.rs') == b'test source'
        assert json.loads(archive.read('memory_plan.json'))['peak_graph_value_bytes'] == 1536
    (tmp_path/'compiled/registry/kernel_0.bin').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed after preparation'):
        build_package(tmp_path, tmp_path/'tampered.fxbx')
