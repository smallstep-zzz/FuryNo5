import unittest
from unittest.mock import patch

import torch

from tplmachine.graph_capture import capture_for_export
from tplmachine.public_decompositions import checked_int32_token_ids
from tplmachine.row_gather import (
    advanced_index_request, build_row_gather, checked_index_spec, compile_row_gather, element_gather_request, index_select_request,
    row_gather_index_range, row_gather_request,
)


def get_request(model, table, indices, *, decompose=False):
    args = (table, indices)
    if decompose:
        model = torch.export.export(model, args, strict=False).run_decompositions({})
    export = capture_for_export(model, args)
    gather = next(node for node in export.graph.nodes if node.target == torch.ops.aten.gather.default)
    return row_gather_request(gather)


class RowGatherTest(unittest.TestCase):
    def test_index_select_uses_one_vector_on_the_selected_axis(self):
        class Select(torch.nn.Module):
            def forward(self, x, index):
                return x.index_select(-2, index)

        x = torch.ones(3, 4, 5)
        ids = torch.tensor([3, 0, 3])
        ep = capture_for_export(Select(), (x, ids))
        node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.index_select.default)
        (_, index), attrs, consumed = index_select_request(node)
        self.assertEqual(attrs, {'dim': 1, 'vector': True})
        self.assertEqual(consumed, set())
        spec = {'kind': 'user_input', 'shape': [3], 'stride': [1], 'dtype': 'int64'}
        self.assertEqual(checked_index_spec(index, spec, {node}, 4, supports_int64=True)['value_range'],
                         {'min': 0, 'max_exclusive': 4})

    def test_single_advanced_index_wraps_within_the_checked_axis(self):
        class Index(torch.nn.Module):
            def forward(self, table, ids):
                return table[ids]

        table = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        indices = torch.tensor([-4, -1, 0, 3])
        ep = capture_for_export(Index(), (table, indices))
        node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.index.Tensor)
        (_, index), attrs, consumed = advanced_index_request(node)
        self.assertEqual(consumed, set())
        self.assertEqual(attrs, {'wrap_negative': True})
        spec = {'kind': 'user_input', 'shape': [4], 'stride': [1], 'dtype': 'int64'}
        self.assertEqual(checked_index_spec(index, spec, {node}, 4, supports_int64=True, **attrs)['value_range'],
                         {'min': -4, 'max_exclusive': 4})
        torch.testing.assert_close(Index()(table, indices), table.index_select(0, indices % 4))

    def test_batched_graph_uses_one_checked_index_per_row(self):
        class Gather(torch.nn.Module):
            def forward(self, table, indices):
                return table.gather(1, indices.long()[:, :, None].expand(-1, -1, table.shape[-1]))

        table = torch.arange(40 * 384, dtype=torch.float32).reshape(1, 40, 384)
        indices = checked_int32_token_ids(torch.tensor([[39, 0, 39]]), table.shape[1])
        operands, attrs, consumed = get_request(Gather(), table, indices)
        self.assertEqual([operand.op for operand in operands], ['placeholder', 'placeholder'])
        self.assertEqual(attrs, {})
        self.assertIn('aten.expand.default', {str(node.target) for node in consumed})
        self.assertIn('aten.to.dtype', {str(node.target) for node in consumed})
        self.assertTrue(torch.equal(Gather()(table, indices), table.index_select(1, indices.flatten())))

    def test_refuses_indices_that_can_differ_by_column(self):
        class Gather(torch.nn.Module):
            def forward(self, table, indices):
                return table.gather(1, indices)

        with self.assertRaisesRegex(ValueError, 'exclusive index expand'):
            get_request(Gather(), torch.ones(1, 6, 4), torch.zeros(1, 3, 4, dtype=torch.int64))
        ep = capture_for_export(Gather(), (torch.ones(1, 6, 4), torch.zeros(1, 3, 4, dtype=torch.int64)))
        node = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.gather.default)
        (_, ids), attrs, consumed = element_gather_request(node)
        self.assertEqual(attrs, {'dim': 1})
        self.assertEqual(consumed, set())
        original = {'kind': 'user_input', 'shape': [1, 3, 4], 'stride': [12, 4, 1], 'dtype': 'int64'}
        with self.assertRaisesRegex(ValueError, 'compatible consumer'):
            checked_index_spec(ids, original, {node}, 6)
        with self.assertRaisesRegex(ValueError, 'exclusive'):
            checked_index_spec(ids, original, set(), 6, supports_int64=True)
        self.assertEqual(checked_index_spec(ids, original, {node}, 6, supports_int64=True),
                         original | {'dtype': 'int32', 'index_input_dtype': 'int64',
                                     'value_range': {'min': 0, 'max_exclusive': 6}})

    def test_clamps_negative_external_indices_before_lookup(self):
        class Gather(torch.nn.Module):
            def forward(self, table, indices):
                clamped = indices.clamp(min=0).long()
                return table.gather(1, clamped.unsqueeze(-1).expand(-1, -1, table.shape[-1]))

        table = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
        indices = torch.tensor([[-2**31, -1, 5]], dtype=torch.int32)
        for decompose in (False, True):
            operands, attrs, consumed = get_request(Gather(), table, indices, decompose=decompose)
            self.assertEqual([operand.op for operand in operands], ['placeholder', 'placeholder'])
            self.assertEqual(attrs, {'clamp_zero': True})
            self.assertIn('aten.clamp.default', {str(node.target) for node in consumed})
            self.assertEqual(row_gather_index_range({'kind': 'user_input', 'dtype': 'int32'}, 6, **attrs),
                             {'min': -2**31, 'max_exclusive': 6})
        self.assertTrue(torch.equal(Gather()(table, indices), table[:, [0, 0, 5]]))
        with self.assertRaises(RuntimeError):
            Gather()(table, torch.tensor([[6]], dtype=torch.int32))

    def test_keeps_live_index_views_outside_the_region(self):
        class Gather(torch.nn.Module):
            def forward(self, table, indices):
                expanded = indices.unsqueeze(-1).expand(-1, -1, table.shape[-1])
                return table.gather(1, expanded), expanded

        with self.assertRaisesRegex(ValueError, 'exclusive index expand'):
            get_request(Gather(), torch.ones(1, 6, 4), torch.zeros(1, 3, dtype=torch.int64))

    def test_source_and_compiler_contract(self):
        table = {'shape': [1, 40, 384], 'stride': [15360, 384, 1], 'dtype': 'float32'}
        indices = {'shape': [1, 3], 'stride': [3, 1], 'dtype': 'int32'}
        program = build_row_gather([table, indices], {})
        self.assertEqual(program.shape, (1, 3, 384))
        self.assertEqual(program.output_stride, (1152, 384, 1))
        self.assertIn('gather(packed_table, packed_indices, V)', program.dsl)
        with patch('tplmachine.tcl_compiler.compile_source') as compile_source:
            compile_row_gather([table, indices], {})
        args, _ = compile_source.call_args
        self.assertEqual(args[0], program.dsl)
        self.assertEqual(args[1]['input_constraints'], [
            {'input': 'p1', 'kind': 'integer_range', 'minimum': 0, 'maximum_exclusive': 40},
        ])

    def test_bounds_and_dense_contract(self):
        indices = {'shape': [3], 'stride': [1], 'dtype': 'int32', 'kind': 'user_input'}
        self.assertEqual(row_gather_index_range(indices, 6), {'min': 0, 'max_exclusive': 6})
        self.assertEqual(row_gather_index_range(indices | {'value_range': {'min': 2, 'max_exclusive': 4}}, 6),
                         {'min': 2, 'max_exclusive': 4})
        for change in ({'kind': 'intermediate'}, {'dtype': 'int64'}):
            with self.assertRaisesRegex(ValueError, 'externally checked'):
                row_gather_index_range(indices | change, 6)
        for bad_indices in (torch.tensor([-1]), torch.tensor([6]), torch.tensor([2**32])):
            with self.assertRaisesRegex(ValueError, 'outside'):
                checked_int32_token_ids(bad_indices, 6)

        table = {'shape': [6, 4], 'stride': [4, 1], 'dtype': 'bfloat16'}
        self.assertEqual(build_row_gather([table, indices], {}).shape, (3, 4))
        with self.assertRaisesRegex(ValueError, 'dense'):
            build_row_gather([table | {'stride': [8, 1]}, indices], {})
        with self.assertRaisesRegex(ValueError, 'batch-one'):
            build_row_gather([table | {'shape': [2, 6, 4]}, indices], {})


if __name__ == '__main__':
    unittest.main()
