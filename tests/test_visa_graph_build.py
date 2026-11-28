"""Graph code generation and buffer lifetime invariants."""

import pytest

from tplmachine.io import InputError
from tplmachine.visa_graph import SCHEMA
from tplmachine.visa_graph_build import generate_graph_project


def graph_fixture():
    values = {
        name: dict(shape=[256, width], dtype='bf16', source=source)
        for name, width, source in [
            ('x', 64, 'input'), ('weight_up', 64, 'constant'), ('weight_down', 256, 'constant'),
            ('relu', 256, 'kernel'), ('left', 256, 'kernel'), ('right', 256, 'kernel'),
        ]
    }
    steps = [
        dict(id=f'kernel_{index}', op='gemm', inputs=inputs, output=output, epilogue=epilogue,
             gemm=dict(m=256, n=256, k=k), release=release)
        for index, (inputs, output, epilogue, k, release) in enumerate([
            (['x', 'weight_up'], 'relu', 'relu', 64, []),
            (['relu', 'weight_down'], 'left', 'none', 256, []),
            (['relu', 'weight_down'], 'right', 'none', 256, ['relu']),
        ])
    ]
    return dict(schema=SCHEMA, inputs=['x'], outputs=['left', 'right'], values=values, steps=steps)


def test_graph_project_preserves_fanout_on_device(tmp_path):
    project = tmp_path/'generated'
    result = generate_graph_project(graph_fixture(), project)
    assert [row['entry'] for row in result['kernels']] == [
        f'fury_visa_graph::kernel_{i}::gemm_kernel' for i in range(3)
    ]
    code = (project/'src/main.rs').read_text()
    last_alias = 'value(&live, resident, "relu")?.alias(..)?.try_into()?;'
    assert code.count(last_alias) == 2
    assert code.rfind(last_alias) < code.index('live.remove("relu");')
    assert code.count('device.launch(gemm_kernel, (&a, &b)).await?') == 3
    assert '.commit_cast_relu::<bf16>()' in (project/'src/kernel_0.rs').read_text()
    assert '.commit_cast_relu::<bf16>()' not in (project/'src/kernel_1.rs').read_text()


def test_graph_project_rejects_early_release_or_incompatible_shape(tmp_path):
    plan = graph_fixture()
    plan['steps'][1]['release'] = ['relu']
    with pytest.raises(InputError, match='liveness'):
        generate_graph_project(plan, tmp_path/'early_release')
    plan['steps'][1]['release'] = []
    plan['values']['weight_down']['shape'] = [256, 128]
    with pytest.raises(InputError, match='operand shapes'):
        generate_graph_project(plan, tmp_path/'bad_shape')


def test_whole_candidate_groups_only_a_private_hbm_edge(tmp_path):
    plan = graph_fixture()
    with pytest.raises(InputError, match='two dependent GEMM'):
        generate_graph_project(plan, tmp_path/'fanout', whole=True)
    plan['steps'].pop()
    del plan['values']['right']
    plan['outputs'] = ['left']
    plan['steps'][1]['release'] = ['relu']
    root = tmp_path/'whole'
    result = generate_graph_project(plan, root, whole=True)
    assert len(result['kernels']) == 1
    assert result['kernels'][0]['logical_steps'] == ['kernel_0', 'kernel_1']
    assert result['kernels'][0]['grouped_value_storage'] == 'HBM'
    host = (root/'src/main.rs').read_text()
    device = (root/'src/kernel_0.rs').read_text()
    assert host.count('device.launch(') == 1
    assert device.count('#[device(chip = 1)]') == 1
    assert 'let hidden = projection_0(device, a, b);' in device
    assert 'projection_1(device, &hidden, c)' in device
    assert 'm![J, H]>' in device


def test_aligned_candidate_keeps_output_width_and_active_slice_proof(tmp_path):
    root = tmp_path/'aligned'
    result = generate_graph_project(graph_fixture(), root, aligned=True)
    assert all(row['tile'] == [16, 128] and row['contiguous_output_row_bytes'] == 256
               for row in result['kernels'])
    source = (root/'src/kernel_1.rs').read_text()
    assert 'm![I / 16, J / 128, 1 # 8]' in source


def test_aligned_candidate_falls_back_when_rhs_tile_exceeds_trf(tmp_path):
    plan = graph_fixture()
    plan['values'] = {name: plan['values'][name] for name in ('x', 'weight_up', 'relu')}
    plan['values']['x']['shape'] = [512, 1024]
    plan['values']['weight_up']['shape'] = [512, 1024]
    plan['values']['relu']['shape'] = [512, 512]
    plan['steps'] = [plan['steps'][0]]
    plan['steps'][0]['gemm'] = {'m': 512, 'n': 512, 'k': 1024}
    plan['outputs'] = ['relu']

    result = generate_graph_project(plan, tmp_path/'fallback', aligned=True)

    row, = result['kernels']
    assert row['tile'] == [32, 32]
    assert row['contiguous_output_row_bytes'] == 64
    assert 'default mapping' in row['alignment_note']


def test_dm_group_uses_consumer_slice_and_never_spills_hidden(tmp_path):
    plan = graph_fixture()
    plan['steps'].pop()
    del plan['values']['right']
    plan['outputs'] = ['left']
    plan['steps'][1]['release'] = ['relu']
    root = tmp_path/'dm'
    result = generate_graph_project(plan, root, whole=True, aligned=True, dm=True)
    assert result['kernels'][0]['grouped_value_storage'] == 'DM'
    assert result['kernels'][0]['tiles'] == [[16, 256], [16, 128]]
    device = (root/'src/kernel_0.rs').read_text()
    assert 'pub type Slice0 = Slice1;' in device
    assert device.count('output.to_hbm(') == 1
    assert device.count('a.to_dm(') == 1
    assert ') -> DmTensor<bf16, Chip, Cluster, Slice1, m![I % 16, H]>' in device
    assert 'a: &DmTensor<bf16, Chip, Cluster, Slice1, m![I % 16, H]>' in device
