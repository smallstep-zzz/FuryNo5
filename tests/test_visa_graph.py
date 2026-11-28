"""Static graph planner boundaries and exported tensor provenance."""

import json

import pytest

from tplmachine.io import InputError, file_digest
from tplmachine.visa_graph import NUMERIC_CONTRACT, plan_export, plan_program, tcl_baseline
from tplmachine.visa_graph_build import generate_graph_project


torch = pytest.importorskip('torch')


class TwoProjection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(64, 256, bias=False, dtype=torch.bfloat16)
        self.down = torch.nn.Linear(256, 256, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


def test_roundtrip_whole_export_fuses_only_internal_linear_relu(tmp_path):
    x = torch.zeros(256, 64, dtype=torch.bfloat16)
    model = TwoProjection().eval()
    capture = tmp_path/'model.pt2'
    torch.export.save(torch.export.export(model, (x,)), capture)
    plan, constants = plan_export(capture)
    first, second = plan['steps']
    assert plan['source_export_sha256'] == file_digest(capture)
    assert plan['numeric_contract'] == NUMERIC_CONTRACT
    assert plan['output_structure'] == 'tensor'
    assert plan['outputs'] == [second['output']]
    assert first['epilogue'] == 'relu'
    assert first['gemm'] == {'m': 256, 'n': 256, 'k': 64}
    assert second['gemm'] == {'m': 256, 'n': 256, 'k': 256}
    assert first['output'] == second['inputs'][0]
    assert second['release'] == [first['output']]
    assert first['nodes'][0] not in plan['values']
    assert [row['target'] for row in plan['nodes'] if row['id'] in first['nodes']] == [
        'aten.linear.default', 'aten.relu.default']
    assert torch.equal(constants[first['inputs'][1]], model.up.weight)
    assert torch.equal(constants[second['inputs'][1]], model.down.weight)
    baseline = tcl_baseline(plan)
    assert baseline.input_ids == (first['inputs'][0], first['inputs'][1], second['inputs'][1])
    assert baseline.dsl.count('tk.EinsumByDpe') == 2
    assert 'if %0 < f0.0 { f0.0 } else { %0 }' in baseline.dsl
    json.dumps(plan, allow_nan=False)
    with pytest.raises(InputError, match='enabled ReLU fusion'):
        plan_export(capture, fuse=False)


def test_mixed_embedding_projection_preserves_rank_three_abi(tmp_path):
    class Indexed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(320, 128, dtype=torch.bfloat16)
            self.projection = torch.nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
            self.unused = torch.nn.Parameter(torch.ones(3))

        def forward(self, ids):
            return self.projection(self.table(ids))

    ids = torch.arange(256, dtype=torch.int32).reshape(1, 256)
    plan, constants = plan_program(torch.export.export(Indexed().eval(), (ids,)))
    gather, projection = plan['steps']
    assert len(constants) == 2
    assert plan['values']['ids'] == {'shape': [1, 256], 'dtype': 'int32', 'source': 'input'}
    assert gather['op'] == 'embedding'
    assert projection['inputs'][0] == gather['output']
    assert projection['gemm'] == {'m': 256, 'n': 256, 'k': 128}
    assert plan['values'][projection['output']]['shape'] == [1, 256, 256]
    generated = generate_graph_project(plan, tmp_path/'project')
    assert generated['resident_protocol'] == 1
    assert generated['kernels'][0]['entry'] == 'fury_visa_graph::kernel_0::lookup'
    with pytest.raises(InputError, match='TCL comparator'):
        tcl_baseline(plan)


def test_fanout_is_preserved_and_release_occurs_at_last_consumer():
    class Forked(TwoProjection):
        def forward(self, x):
            intermediate = self.up(x)
            return self.down(intermediate), self.down(self.down(intermediate))

    x = torch.zeros(256, 64, dtype=torch.bfloat16)
    plan, constants = plan_program(torch.export.export(Forked().eval(), (x,)))
    source, left, right, last = plan['steps']
    assert plan['output_structure'] == 'tuple'
    assert plan['outputs'] == [left['output'], last['output']]
    assert source['output'] == left['inputs'][0] == right['inputs'][0]
    assert source['release'] == left['release'] == []
    assert right['release'] == [source['output']]
    assert last['release'] == [right['output']]
    assert left['inputs'][1] == right['inputs'][1] == last['inputs'][1]
    assert len(constants) == 2


def test_explicit_rejection_for_relu_with_visible_preactivation_and_unsupported_operation():
    class Visible(TwoProjection):
        def forward(self, x):
            intermediate = self.up(x)
            return intermediate, intermediate.relu()

    class Gelu(TwoProjection):
        def forward(self, x):
            return self.down(torch.nn.functional.gelu(self.up(x)))

    class Duplicate(TwoProjection):
        def forward(self, x):
            value = self.down(self.up(x))
            return value, value

    x = torch.zeros(256, 64, dtype=torch.bfloat16)
    with pytest.raises(InputError, match='unshared linear producer'):
        plan_program(torch.export.export(Visible().eval(), (x,)))
    with pytest.raises(InputError, match='unsupported target or bias: aten.gelu'):
        plan_program(torch.export.export(Gelu().eval(), (x,)))
    with pytest.raises(InputError, match='Repeated output tensor IDs'):
        plan_program(torch.export.export(Duplicate().eval(), (x,)))
