from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tplmachine.confidence_features import build_confidence_features, compile_confidence_features


def specs(batch, choices):
    return [{'shape': [batch, choices], 'stride': [choices, 1], 'dtype': dtype}
            for dtype in ('float32', 'int32')]


class ConfidenceFeaturesTests(unittest.TestCase):
    def test_shape_dtype_and_dense_stride_guards(self):
        for change in ({'dtype': 'int64'}, {'stride': [6, 2]}, {'shape': [2, 2]}):
            probabilities, keep = specs(2, 3)
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_confidence_features([probabilities, keep | change])
        for batch, choices in ((1, 0), (1, 4097), (1024, 4096)):
            with self.subTest(batch=batch, choices=choices), self.assertRaises(ValueError):
                build_confidence_features(specs(batch, choices))

    def test_singleton_and_tie_paths_preserve_feature_order(self):
        singleton = build_confidence_features(specs(1, 1))
        self.assertIn('gap: [B]/f32 = reshape(top)', singleton)
        self.assertNotIn('top_flags', singleton)
        multiple = build_confidence_features(specs(2, 3))
        self.assertIn('ve.exec(%0 ^_i %1)', multiple)
        self.assertIn('if %2 > f1.0 { f0.0 } else { %3 }', multiple)
        self.assertIn('if %0 != i0 { f1.0 } else { f0.0 }', multiple)
        for value in (singleton, multiple):
            fields = ['reshape(top)', 'reshape(gap)', 'reshape(entropy)', 'reshape(count_feature)']
            indexes = [value.index(field) for field in fields]
            self.assertEqual(indexes, sorted(indexes))
            self.assertNotIn('/bf16', value)

    def test_compiler_contract_matches_dense_fp32_output(self):
        with patch('tplmachine.tcl_compiler.compile_source', return_value=SimpleNamespace(contract='contract')) as compile:
            self.assertEqual(compile_confidence_features(specs(2, 3), {}), 'contract')
        source, contract = compile.call_args.args
        self.assertEqual(source, build_confidence_features(specs(2, 3)))
        self.assertEqual([v['user_index'] for v in contract['inputs']], [0, 1])
        self.assertEqual(contract['outputs'], [{'name': 'y', 'shape': [2, 4], 'stride': [4, 1], 'dtype': 'float32'}])

    def test_graph_match_preserves_external_uses_and_exact_formula(self):
        try:
            import torch
        except ImportError:
            self.skipTest('optional torch is unavailable')
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.graph_confidence import collect_confidence_features

        class Features(torch.nn.Module):
            def __init__(self, divisor, use_indices):
                super().__init__()
                self.divisor = divisor
                self.use_indices = use_indices

            def forward(self, x, keep):
                p = x.softmax(-1)
                top, indices = p.topk(2, -1)
                n = keep.bool().sum(-1).clamp(min=2).float()
                entropy = -(p * p.clamp_min(1e-9).log()).sum(-1) / n.log()
                y = torch.stack((top[:, 0], top[:, 0] - top[:, 1], entropy, n / self.divisor), -1)
                return (y, indices) if self.use_indices else y

        inputs = torch.zeros(2, 3), torch.ones(2, 3, dtype=torch.int32)
        for divisor, indices, matches in ((255., False, 1), (256., False, 0), (255., True, 0)):
            graph = capture_for_export(Features(divisor, indices), inputs).graph
            records, consumed = collect_confidence_features(graph)
            self.assertEqual(len(records), matches)
            self.assertTrue(all(node.op == 'call_function' for node in consumed))
