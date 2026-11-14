"""Offline checks for a single-kernel replacement and its admission gates."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from fxbex.execution_fxb import read_execution_plan
from tplmachine.fxb_export.execution_fxb import export_execution_plan
from tplmachine.kernel_replacement import kernel_specs, replace_kernel


@pytest.fixture
def fixture(tmp_path):
    spec = {'shape': [1, 2], 'stride': [2, 1], 'dtype': 'float32'}
    plan = {
        'schema': 'tclmachine.execution-plan.v1',
        'source_metadata': {'architecture': 'RepeatedKernelFixture'},
        'compatibility': {'torch': 'test', 'furiosa-torch': 'test', 'furiosa-tcc': 'test'},
        'compiler_identity': {'version': 'test', 'revision': 'test'},
        'device_config': {'fusion': 8, 'mesh': 'single'},
        'tensors': {'x': dict(spec, kind='user_input'), 'state': dict(spec, kind='state', initial='zeros'),
                    **{name: dict(spec, kind='intermediate') for name in ('a', 'b', 'out')}},
        'kernels': {},
        'entries': {'forward': {'inputs': ['x'], 'outputs': ['out'], 'state_updates': {'state': 'out'}, 'steps': [
            {'kernel': 'hot', 'inputs': ['x'], 'outputs': ['a']},
            {'kernel': 'hot', 'inputs': ['a'], 'outputs': ['b']},
            {'kernel': 'cold', 'inputs': ['b', 'state'], 'outputs': ['out']},
        ]}},
    }
    for name, inputs in (('hot', ['input ABI']), ('cold', ['input ABI', 'state ABI'])):
        raw = name.encode()
        edf = tmp_path / f'{name}.edf'
        edf.write_bytes(raw)
        plan['kernels'][name] = {'edf_path': str(edf), 'edf_sha256': sha256(raw).hexdigest(),
                                 'abi': {'inputs': inputs, 'outputs': ['result ABI']}, 'expected_num_fusion': 8}
    baseline = tmp_path / 'baseline.fxbx'
    export_execution_plan(plan, baseline, verify_official=False)
    edf = tmp_path / 'replacement.edf'
    edf.write_bytes(b'new hot EDF')
    inputs, outputs = kernel_specs(plan, 'hot')
    replacement = {
        'edf_path': str(edf), 'edf_sha256': sha256(edf.read_bytes()).hexdigest(),
        'abi': plan['kernels']['hot']['abi'], 'inputs': inputs, 'outputs': outputs,
        'compatibility': plan['compatibility'], 'compiler_identity': plan['compiler_identity'],
        'expected_num_fusion': 8, 'target_npu': 'renegade-8pe', 'compilation': 'completed',
    }
    return baseline, replacement


def test_replace_reuses_other_kernels_and_preserves_stateful_dataflow(tmp_path, fixture):
    baseline, replacement = fixture
    output = tmp_path / 'trial.fxbx'
    report = replace_kernel(baseline, output, 'hot', replacement, verify_official=False)
    old, new = read_execution_plan(baseline), read_execution_plan(output)
    assert report['replaced_calls'] == 2 and report['unchanged_kernels'] == 1
    assert {k: v for k, v in new.items() if k != 'kernels'} == {k: v for k, v in old.items() if k != 'kernels'}
    assert new['kernels']['cold'] == old['kernels']['cold']
    assert new['kernels']['hot']['edf_sha256'] == replacement['edf_sha256']
    with ZipFile(output) as trial:
        assert trial.read(new['kernels']['hot']['member']) == b'new hot EDF'
        assert trial.read(new['kernels']['cold']['member']) == b'cold'


@pytest.mark.parametrize(('field', 'value', 'message'), [
    ('inputs', [{'shape': [2, 1], 'stride': [1, 1], 'dtype': 'float32'}], 'logical inputs'),
    ('abi', {'inputs': ['different ABI'], 'outputs': ['result ABI']}, 'physical EDF inputs'),
    ('edf_sha256', 'a' * 64, 'unchanged replacement EDF'),
])
def test_replacement_mismatch_never_publishes(tmp_path, fixture, field, value, message):
    baseline, replacement = fixture
    output = tmp_path / 'trial.fxbx'
    replacement[field] = value
    with pytest.raises(ValueError, match=message):
        replace_kernel(baseline, output, 'hot', replacement, verify_official=False)
    assert not output.exists()
