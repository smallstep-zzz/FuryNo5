"""The audit retains typed evidence even when the vISA planner rejects a graph."""

import pytest

from tplmachine.io import file_digest
from tplmachine.visa_graph_audit import audit_export


torch = pytest.importorskip('torch')


def capture(tmp_path, model, example):
    path = tmp_path/'model.pt2'
    torch.export.save(torch.export.export(model.eval(), (example,)), path)
    return path


def test_rejected_input_keeps_observations_of_later_operators(tmp_path):
    class Indexed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.table = torch.nn.Embedding(128, 32, dtype=torch.bfloat16)

        def forward(self, ids):
            return self.table(ids).relu()

    path = capture(tmp_path, Indexed(), torch.arange(40, dtype=torch.int32).reshape(1, 40))
    report = audit_export(path)
    assert report['capture_sha256'] == file_digest(path)
    assert report['admission']['status'] == 'rejected'
    assert 'ids requires a static dense rank-two BF16' in report['admission']['first_error']
    assert report['input_abi'][0]['tensors'][0]['dtype'] == 'int32'
    assert report['input_abi'][0]['tensors'][0]['shape'] == [1, 40]
    assert report['counts']['operations'] == report['counts']['operator_targets'] == 2
    assert [row['target'] for row in report['first_operations']] == ['aten.embedding.default', 'aten.relu.default']
    assert report['output_abi'][0]['tensors'][0]['shape'] == [1, 40, 32]
    assert report['state']['tensor_families'][0]['known_logical_bytes'] == 128 * 32 * 2


def test_admitted_plan_reports_fused_step_count_separately(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(64, 256, bias=False, dtype=torch.bfloat16), torch.nn.ReLU())
    report = audit_export(capture(tmp_path, model, torch.zeros(256, 64, dtype=torch.bfloat16)))
    assert report['admission']['status'] == 'admitted'
    assert report['admission']['steps'] == 1
    assert report['counts']['operations'] == 2
    assert len(report['graph_sha256']) == 64
