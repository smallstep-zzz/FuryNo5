"""Bounded bool predicate plans preserve numeric EDF boundaries."""
import unittest

try:
    import torch
except ImportError:
    torch = None

from tplmachine.edf_export import _tensor
from tplmachine.mask_predicate import build_mask_predicate, collect_mask_predicates, materialize_cross_comparisons


@unittest.skipIf(torch is None, 'optional PyTorch')
class MaskPredicate(unittest.TestCase):
    def test_cross_broadcast_uses_two_shared_copies_and_keeps_numeric_where(self):
        class Compare(torch.nn.Module):
            def forward(self, x, y, lhs, rhs):
                return torch.where(lhs <= rhs, x, y), x.masked_fill(lhs >= rhs, -9.)

        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        args = (x, -x, x[:, :1].contiguous(), x[:1])
        model = Compare()
        with torch.no_grad():
            ep = torch.export.export(model, args, strict=False)
        self.assertEqual(materialize_cross_comparisons(ep), 2)
        self.assertEqual(sum(node.target == torch.ops.aten.expand_copy.default for node in ep.graph.nodes), 2)
        records, consumed = collect_mask_predicates(ep.graph)
        self.assertEqual(len(records), 2)
        self.assertEqual({str(node.target) for node in consumed}, {'aten.le.Tensor', 'aten.ge.Tensor'})
        torch.testing.assert_close(ep.module()(*args), model(*args), atol=0, rtol=0)

    def test_literal_mask_can_broadcast_combined_with_runtime_predicate(self):
        from tplmachine.edf_export import bind_exported
        from tplmachine.static_values import collect_static_values

        class Mask(torch.nn.Module):
            def forward(self, x):
                literal = torch.zeros((1, x.shape[1], 1), dtype=torch.bool)
                return x.masked_fill(literal, 3.), x.masked_fill(literal | (x > 0), 4.)

        args = (torch.ones(1, 16, 8),)
        ep = torch.export.export(Mask(), args, strict=False)
        binding = bind_exported(ep, args)
        _, provenance = collect_static_values(ep, binding, with_provenance=True)
        records, _ = collect_mask_predicates(ep.graph, static_provenance=provenance)
        self.assertEqual(len(records), 2)
        programs = [build_mask_predicate([_tensor(v.meta['val'], v.name) for v in values], attrs)
                    for values, attrs in records.values()]
        self.assertIn('tk.TensorOperation', programs[0].dsl)
        self.assertNotIn('/i32', programs[0].dsl)
        self.assertIn('full(0)', programs[1].dsl)
        self.assertIn('tk.Elementwise', programs[1].dsl)

    def test_box_bounds_share_one_predicate_across_two_numeric_sinks(self):
        class Bounds(torch.nn.Module):
            def forward(self, boxes, scores):
                keep = ((boxes > .01) & (boxes < .99)).all(-1, keepdim=True)
                return boxes.masked_fill(~keep, 0.), scores.masked_fill(~keep, float('-inf'))

        boxes = torch.full((1, 8, 4), .4)
        boxes[:, 0, 0] = .01
        boxes[:, 1, 2] = .99
        scores = torch.ones((1, 8, 91))
        model = Bounds()
        ep = torch.export.export(model, (boxes, scores), strict=False)
        records, consumed = collect_mask_predicates(ep.graph)
        self.assertEqual(len(records), 2)
        self.assertEqual({str(n.target) for n in consumed},
                         {'aten.gt.Scalar', 'aten.lt.Scalar', 'aten.__and__.Tensor',
                          'aten.all.dim', 'aten.bitwise_not.default'})
        for sink, (operands, attrs) in records.items():
            specs = [_tensor(n.meta['val'], n.name) for n in operands]
            program = build_mask_predicate(specs, attrs)
            self.assertEqual(program.shape, tuple(sink.meta['val'].shape))
            self.assertNotIn('/bool', program.dsl)
            self.assertIn('tk.ReduceByVe', program.dsl)
            self.assertIn('to_f31', program.dsl)
            self.assertIn('sum3: [', program.dsl)
            thresholds = [s['scalar'] for s in attrs['steps'] if s['op'] == 'compare']
            self.assertEqual(thresholds, torch.tensor([.01, .99], dtype=torch.float32).tolist())
        bounded_boxes, bounded_scores = model(boxes, scores)
        self.assertTrue(torch.all(bounded_boxes[:, :2] == 0))
        self.assertTrue(torch.all(bounded_scores[:, :2] == -torch.inf))
        self.assertEqual(bounded_scores[0, 2, 0], 1)

    def test_escaping_and_external_bool_have_independent_boundaries(self):
        class Mask(torch.nn.Module):
            def forward(self, values, user_mask):
                predicate = values > 0.
                return values.masked_fill(predicate, 1.), predicate, values.masked_fill(user_mask, 2.)

        args = (torch.ones(2, 5), torch.ones(2, 5, dtype=torch.bool))
        ep = torch.export.export(Mask(), args, strict=False)
        records, consumed = collect_mask_predicates(ep.graph)
        self.assertEqual(len(records), 3)
        self.assertEqual(consumed, set())
        self.assertEqual(sorted(attrs['steps'][0]['op'] for _, attrs in records.values()),
                         ['bool_input', 'bool_input', 'compare'])

    def test_inclusive_comparison_uses_ordered_less_or_equal(self):
        class Mask(torch.nn.Module):
            def forward(self, x):
                return x.masked_fill((x <= 0.) | (x >= 2.), 3.)

        x = torch.tensor([[-float('inf'), -0., 1., 2., float('inf'), float('nan')]])
        ep = torch.export.export(Mask(), (x,), strict=False)
        records, consumed = collect_mask_predicates(ep.graph)
        self.assertTrue({'aten.le.Scalar', 'aten.ge.Scalar'} <= {str(node.target) for node in consumed})
        (values, attrs), = records.values()
        program = build_mask_predicate([_tensor(v.meta['val'], v.name) for v in values], attrs)
        self.assertIn('if %0 < f0.0', program.dsl)
        self.assertIn('if %0 == f2.0', program.dsl)
        self.assertNotIn('if %0 <=', program.dsl)

    def test_tensor_compare_claims_a_numeric_sink_and_bounded_broadcast(self):
        class Compare(torch.nn.Module):
            def forward(self, values, left, right):
                return values.masked_fill(left <= right, -13.)

        model = Compare()
        values = torch.ones(2, 4)
        right = torch.zeros(1, 4)
        ep = torch.export.export(model, (values, values.clone(), right), strict=False)
        records, consumed = collect_mask_predicates(ep.graph)
        self.assertEqual({str(n.target) for n in consumed}, {'aten.le.Tensor'})
        (operands, attrs), = records.values()
        program = build_mask_predicate([_tensor(n.meta['val'], n.name) for n in operands], attrs)
        self.assertEqual(program.shape, (2, 4))
        self.assertIn('-_fxp_sat', program.dsl)
        self.assertIn('transmute', program.dsl)

        cross = torch.export.export(model, (values, torch.ones(2, 1), right), strict=False)
        self.assertEqual(collect_mask_predicates(cross.graph), ({}, set()))
