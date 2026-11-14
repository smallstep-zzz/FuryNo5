import unittest
from unittest.mock import Mock, patch

try:
    import torch
except ImportError:
    torch = None

from tplmachine.proposal_selection import (
    build_proposal_index_plan, collect_proposal_indices, compile_proposal_index_plan,
)


class Region(torch.nn.Module if torch is not None else object):
    def __init__(self, *, largest=True, sorted_=True, extra=False, other=False):
        super().__init__()
        self.largest = largest
        self.sorted = sorted_
        self.extra = extra
        self.other = other

    def forward(self, logits, table):
        maximum = logits.max(-1).values
        indices = maximum.topk(2, dim=-1, largest=self.largest, sorted=self.sorted).indices
        result = table.gather(1, indices.unsqueeze(-1).expand(-1, -1, 4))
        if self.other:
            sliced = torch.ops.aten.slice.Tensor(indices, 1, 0, 2, 1)
            other = (table + 1).gather(1, sliced.unsqueeze(-1).expand(-1, -1, 4))
            return result, other
        return (result, indices) if self.extra else result


def score_spec(rows, classes):
    return {'shape': [1, rows, classes], 'stride': [rows * classes, classes, 1], 'dtype': 'float32'}


@unittest.skipIf(torch is None, 'optional PyTorch')
class ProposalSelectionTests(unittest.TestCase):
    def capture(self, module, *, logits=None):
        if logits is None:
            logits = torch.zeros((1, 8, 5))
        table = torch.arange(32, dtype=torch.float32).reshape(1, 8, 4)
        return torch.export.export(module, (logits, table), strict=False).graph

    def test_shares_one_index_result_for_multiple_gathers_and_full_slices(self):
        indices, gathers, consumed = collect_proposal_indices(self.capture(Region(other=True)))
        index, = indices
        self.assertEqual(([value.name for value in indices[index][0]], indices[index][1]),
                         (['logits'], {'k': 2}))
        self.assertEqual(len(gathers), 2)
        self.assertTrue(all(operands[1] is index and attrs == {} for operands, attrs in gathers.values()))
        self.assertIn('aten.slice.Tensor', {str(node.target) for node in consumed})
        self.assertNotIn(index, consumed)

    def test_rejects_unsorted_smallest_noncontiguous_or_exported_indices(self):
        for module, inputs in ((Region(sorted_=False), {}), (Region(largest=False), {}),
                               (Region(extra=True), {}),
                               (Region(), {'logits': torch.zeros((1, 5, 8)).transpose(-1, -2)})):
            with self.subTest(module=module, inputs=inputs):
                self.assertEqual(collect_proposal_indices(self.capture(module, **inputs)), ({}, {}, set()))


class ProposalPlanTests(unittest.TestCase):
    def test_observed_shape_reuses_bounded_rank_tiles(self):
        plan = build_proposal_index_plan([score_spec(676, 91)], {'k': 100})
        ranks = {key: spec for key, spec in plan['kernels'].items() if spec['kind'] == 'ranks'}
        self.assertEqual(set(spec['attrs']['count'] for spec in ranks.values()), {4, 32})
        self.assertEqual(sum(step['kernel'] in ranks for step in plan['steps']), 22)
        self.assertEqual(plan['tensors'][plan['outputs'][0]], {
            'shape': [1, 100], 'stride': [100, 1], 'dtype': 'int32', 'kind': 'intermediate'})

    def test_compilation_receipt_records_ordering_and_abi(self):
        receipt = {'edf_path': 'artifact.edf', 'edf_sha256': 'x', 'abi': {},
                   'expected_num_fusion': 8, 'compatibility': {}, 'compiler_identity': {}}
        with patch('tplmachine.proposal_selection._proposal_source', return_value='tcl source'):
            with patch('tplmachine.tcl_compiler.compile_source', return_value=Mock(contract=receipt)) as compiler:
                plan = compile_proposal_index_plan([score_spec(8, 5)], {'k': 2})
        self.assertEqual(compiler.call_args.args[1]['outputs'], [
            {'name': 'y', 'shape': [1, 2], 'dtype': 'int32', 'stride': [2, 1]}])
        self.assertIn('PyTorch topk does not specify', plan['source_identity']['selection_semantics']['ties'])
        self.assertIn('NaN first', plan['source_identity']['selection_semantics']['scores'])


if __name__ == '__main__':
    unittest.main()
