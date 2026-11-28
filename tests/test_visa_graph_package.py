import base64
from contextlib import ExitStack
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from tplmachine.io import MAX_BYTES, file_digest, read_json, write_json
from tplmachine.visa_graph_package import VisaGraphAdapter, _validation_response_limit, build_package


def elf_with_image(image):
    names = b'\0.strings\0furiosa_kernels\0.furiosa_image.0\0'
    ident = b'\x7fELF\x02\x01\x01' + bytes(9)
    header = struct.pack('<16sHHIQQQIHHHHHH', ident, 2, 62, 1, 0, 0, 64, 0, 64, 0, 0, 64, 4, 1)
    section = struct.Struct('<IIQQQQIIQQ')
    start = len(header) + section.size * 4
    sections = (bytes(section.size),
                section.pack(1, 3, 0, 0, start, len(names), 0, 0, 1, 0),
                section.pack(names.index(b'furiosa_kernels'), 1, 0, 0, start + len(names), 48, 0, 0, 8, 0),
                section.pack(names.index(b'.furiosa_image.0'), 1, 0, 0, start + len(names) + 48,
                             len(image), 0, 0, 1, 0))
    return header + b''.join(sections) + names + bytes(48) + image


def test_graph_package_exposes_steps_and_verifies_their_artifacts(tmp_path):
    pytest.importorskip('fxbex')
    group = {'step': 'kernel_0', 'entry': 'probe::run', 'image': 'kernel_0.bin'}
    registry = {'schema': 'furyno5.visa-graph-registry.v1', 'entries': [
        {**group, 'key': [], 'image_format': VisaGraphAdapter.IMAGE_FORMAT},
    ]}
    paths = {
        'project/target/release/fury-visa-graph': elf_with_image(b'test image'),
        'project/src/kernel_0.rs': b'test source',
        'compiled/registry/kernel_0.bin': b'test image',
        'compiled/registry/registry.json': json.dumps(registry).encode(),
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
    report = {
        'schema': 'furyno5.visa-graph-build.v1', 'status': 'linked_not_executed',
        'generated': {'kernels': [group]},
        'sources': {name: file_digest(tmp_path/name)
                    for name in ['plan.json', 'weights/w.bf16', 'project/src/kernel_0.rs']},
        'compiled_files': {name: file_digest(tmp_path/name)
                           for name in ['project/target/release/fury-visa-graph', 'compiled/registry/kernel_0.bin',
                                        'compiled/registry/registry.json']},
    }
    write_json(tmp_path/'build.json', report)
    package = Path(build_package(tmp_path, tmp_path/'graph.fxbx')['path'])
    with ZipFile(package) as archive:
        steps = json.loads(archive.read('execution_plan.json'))['steps']
        assert archive.read(steps[0]['artifact']) == b'test image'
        assert archive.read('visa/source/kernel_0.rs') == b'test source'
        assert json.loads(archive.read('memory_plan.json'))['peak_graph_value_bytes'] == 1536
    constant_digest = report['sources'].pop('weights/w.bf16')
    write_json(tmp_path/'build.json', report)
    with pytest.raises(ValueError, match='Invalid graph constant: w'):
        build_package(tmp_path, tmp_path/'unsealed-constant.fxbx')
    report['sources']['weights/w.bf16'] = constant_digest
    registry_digest = report['compiled_files'].pop('compiled/registry/registry.json')
    write_json(tmp_path/'build.json', report)
    with pytest.raises(ValueError, match='registry must be sealed'):
        build_package(tmp_path, tmp_path/'unsealed-registry.fxbx')
    report['compiled_files']['compiled/registry/registry.json'] = registry_digest
    write_json(tmp_path/'build.json', report)
    (tmp_path/'compiled/registry/kernel_0.bin').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed after preparation'):
        build_package(tmp_path, tmp_path/'tampered.fxbx')
    report['compiled_files']['compiled/registry/kernel_0.bin'] = file_digest(tmp_path/'compiled/registry/kernel_0.bin')
    write_json(tmp_path/'build.json', report)
    with pytest.raises(ValueError, match='Invalid compiler image section'):
        build_package(tmp_path, tmp_path/'mismatched-image.fxbx')


def test_graph_adapter_uses_typed_rank_three_buffers(tmp_path, monkeypatch):
    adapter = VisaGraphAdapter.__new__(VisaGraphAdapter)
    adapter.root = adapter.report_dir = tmp_path
    adapter.runner = tmp_path/'runner'
    adapter.resident = None
    adapter.kernel_count = 1
    adapter.plan = {'inputs': ['ids'], 'outputs': ['score'],
                    'steps': [{'op': 'embedding', 'inputs': ['table', 'ids']}], 'values': {
                        'ids': {'shape': [1, 2], 'dtype': 'int64', 'source': 'input'},
                        'table': {'shape': [8, 4], 'dtype': 'bf16', 'source': 'constant'},
                        'score': {'shape': [1, 2, 4], 'dtype': 'fp32', 'source': 'kernel'},
                    }}
    weights = tmp_path/'visa/weights'
    weights.mkdir(parents=True)
    weights.joinpath('table.bf16').write_bytes(bytes(64))
    ids = struct.pack('<qq', 3, 7)
    score = struct.pack('<ffffffff', *range(8))

    def runner(argv, **kwargs):
        inputs = Path(argv[argv.index('--input-dir') + 1])
        assert (inputs/'ids.int64').read_bytes() == ids
        assert (inputs/'table.bf16').read_bytes() == bytes(64)
        outputs = Path(argv[argv.index('--output-dir') + 1])
        (outputs/'score.fp32').write_bytes(score)
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps({
            'backend': 'furiosa-opt-rt', 'completed': True, 'kernels': 1,
            'intermediate_host_transfers': 0,
        }))

    monkeypatch.setattr('subprocess.run', runner)
    for invalid_ids in (struct.pack('<qq', -1, 3), struct.pack('<qq', 3, 8)):
        payload = {'inputs': {'ids': base64.b64encode(invalid_ids).decode('ascii')}}
        with pytest.raises(ValueError, match='must contain embedding indices'):
            adapter.validate_predict_inputs(payload)
        with pytest.raises(ValueError, match='must contain embedding indices'):
            adapter.predict(payload)
    result = adapter.predict({'inputs': {'ids': base64.b64encode(ids).decode('ascii')}, 'return_output': True})
    assert result['outputs']['score']['dtype'] == 'float32'
    assert result['outputs']['score']['shape'] == [1, 2, 4]
    assert base64.b64decode(result['outputs']['score']['base64']) == score


def test_graph_adapter_keeps_resident_runner_until_session_closes(tmp_path, monkeypatch):
    plan = {'inputs': ['token'], 'outputs': ['y'], 'steps': [{}], 'values': {
        'token': {'shape': [1], 'dtype': 'int32', 'source': 'input'},
        'y': {'shape': [1], 'dtype': 'int32', 'source': 'kernel'},
    }}
    monkeypatch.setattr(VisaGraphAdapter, 'preflight', staticmethod(lambda *args, **kwargs: plan))
    (tmp_path/'visa/registry').mkdir(parents=True)
    write_json(tmp_path/VisaGraphAdapter.BUILD, {'generated': {'resident_protocol': 1}})
    write_json(tmp_path/VisaGraphAdapter.REGISTRY, {'entries': [{}]})
    (tmp_path/VisaGraphAdapter.RUNNER).write_text(f'#!{sys.executable}\n' + """
import json
from pathlib import Path
import struct
import sys

assert sys.argv[1:] == ['serve', '--weights-dir', str(Path.cwd()/'weights')]
print('{"ready":true}', flush=True)
for count, line in enumerate(sys.stdin, 1):
    command = json.loads(line)
    inputs, outputs = (Path(command[key]) for key in ('input_dir', 'output_dir'))
    assert inputs.is_absolute() and outputs.is_absolute()
    assert sorted(file.name for file in inputs.iterdir()) == ['token.int32']
    (outputs/'y.int32').write_bytes(struct.pack('<i', count))
    print(json.dumps(dict(backend='furiosa-opt-rt', completed=True, kernels=1,
                          intermediate_host_transfers=0)), flush=True)
""")
    with ExitStack() as stack:
        adapter = VisaGraphAdapter(tmp_path, tmp_path, stack)
        worker = adapter.resident.worker
        for expected in (1, 2):
            output = adapter.predict({'seed': 0, 'return_output': True})['outputs']['y']
            assert struct.unpack('<i', base64.b64decode(output['base64'])) == (expected,)
        assert worker.poll() is None
    assert worker.returncode == 0


def test_large_graph_validation_response_uses_the_output_contract(tmp_path):
    names = [f'out_{i}' for i in range(24)]
    plan = {'outputs': names, 'values': {name: {'shape': [512, 512]} for name in names}}
    response = tmp_path/'response.json'
    value = base64.b64encode(bytes(2 * 512 * 512)).decode('ascii')
    write_json(response, {'outputs': dict.fromkeys(names, {'base64': value})})
    assert response.stat().st_size > MAX_BYTES
    assert len(read_json(response, max_bytes=_validation_response_limit(plan))['outputs']) == len(names)
