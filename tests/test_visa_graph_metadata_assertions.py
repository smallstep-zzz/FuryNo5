"""Admission of statically provable torch.export tensor metadata assertions."""

import pytest

from tplmachine.io import InputError
from tplmachine.visa_graph import METADATA_ASSERT_TARGET, plan_export, plan_program, tcl_baseline


torch = pytest.importorskip('torch')
assert_tensor_metadata = torch.ops.aten._assert_tensor_metadata.default


class CheckedEmbedding(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(16, 128, dtype=torch.bfloat16)

    def forward(self, ids):
        assert_tensor_metadata(ids, dtype=torch.int32, device=torch.device('cpu'), layout=torch.strided)
        return self.table(ids)


@pytest.fixture
def checked_embedding():
    ids = torch.arange(8, dtype=torch.int32).reshape(1, 8)
    program = torch.export.export(CheckedEmbedding().eval(), (ids,))
    assertion = next(node for node in program.graph.nodes if node.target == assert_tensor_metadata)
    return program, assertion


def test_exported_int32_assertion_is_proven_without_an_extra_kernel(tmp_path, checked_embedding):
    program, _ = checked_embedding
    path = tmp_path/'checked-embedding.pt2'
    torch.export.save(program, path)

    plan, _ = plan_export(path)

    assert [step['op'] for step in plan['steps']] == ['embedding']
    assertion = next(row for row in plan['nodes'] if row['target'] == METADATA_ASSERT_TARGET)
    assert assertion['inputs'] == ['ids']
    assert assertion['static_checks'] == {'dtype': 'int32', 'device': 'cpu', 'layout': 'strided'}


def test_explicit_shape_and_stride_are_checked_against_the_dense_abi(checked_embedding):
    program, assertion = checked_embedding
    assertion.args = (assertion.args[0], [1, 8], [8, 1], torch.int32)

    plan, _ = plan_program(program)

    checks = next(row for row in plan['nodes'] if row['id'] == assertion.name)['static_checks']
    assert checks['size'] == [1, 8]
    assert checks['stride'] == [8, 1]


@pytest.mark.parametrize(('field', 'value', 'error'), [
    ('size', [1, 7], 'size assertion'),
    ('stride', [0, 1], 'stride assertion'),
    ('dtype', torch.int64, 'dtype assertion'),
    ('device', torch.device('cuda'), 'matching CPU capture'),
    ('layout', torch.sparse_coo, 'matching strided tensor'),
    ('requires_grad', False, 'unsupported tensor metadata assertion fields'),
])
def test_bad_or_unrecognized_assertion_is_rejected(checked_embedding, field, value, error):
    program, assertion = checked_embedding
    assertion.args = assertion.args[:1]
    assertion.kwargs = {**assertion.kwargs, field: value}

    with pytest.raises(InputError, match=error):
        plan_program(program)


def test_tcl_comparator_uses_only_operators_after_metadata_proof():
    class CheckedLinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(64, 256, bias=False, dtype=torch.bfloat16)

        def forward(self, x):
            assert_tensor_metadata(x, dtype=torch.bfloat16)
            return self.proj(x)

    x = torch.zeros(256, 64, dtype=torch.bfloat16)
    plan, _ = plan_program(torch.export.export(CheckedLinear().eval(), (x,)))

    assert tcl_baseline(plan).dsl.count('tk.EinsumByDpe') == 1
