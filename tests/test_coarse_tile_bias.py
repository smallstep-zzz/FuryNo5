import os
import sys
import types
import unittest
from contextlib import nullcontext
from unittest.mock import patch


@unittest.skipUnless(os.environ.get('FURY_TEST_TORCH') == '1', 'explicit Torch oracle opt-in')
class CoarseTileBiasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.set_num_threads(2)

    def lower(self, *, biased=True, tiled=True, groups=1, kernel=3, output_channels=None, forced_tiles=None):
        torch = self.torch
        import torch.nn.functional as functional
        from tplmachine.spatial_convolution import lower_coarse_spatial_convolutions

        padding = kernel//2

        class Original(torch.nn.Module):
            def forward(self, x, weight, bias):
                return functional.conv2d(x, weight, bias if biased else None,
                                         padding=padding, groups=groups)

        sources, inspected = [], {}

        class MockTclModule(torch.nn.Module):
            """CPU projected-write/bias oracle, not a TCL interpreter."""
            def __init__(self, source):
                super().__init__()
                sources.append(source)

            def forward(self, x, weight, bias=None):
                projected = functional.conv2d(x, weight, None, padding=padding, groups=groups)
                if bias is not None:
                    projected = projected+bias.view(1, -1, 1, 1)
                return (projected,)

        package = types.ModuleType('furiosa')
        package.__path__ = []
        sdk = types.ModuleType('furiosa.torch')
        sdk.TclModule = MockTclModule
        package.torch = sdk
        inputs = 2 if groups == 1 else groups
        outputs = output_channels if output_channels is not None else (4 if groups == 1 else groups)
        generator = torch.Generator().manual_seed(127)
        x = torch.randn(1, inputs, 7, 9, generator=generator)
        weight = torch.randn(outputs, inputs//groups, kernel, kernel, generator=generator)
        bias = torch.randn(outputs, generator=generator)
        arguments = (x, weight, bias)
        exported = torch.export.export(Original(), arguments, strict=False)
        input_specs = list(exported.graph_signature.input_specs)
        output_kinds = [spec.kind for spec in exported.graph_signature.output_specs]
        output_tree = exported.call_spec.out_spec
        expected = exported.module()(*arguments)
        original_export = torch.export.export

        def inspect_export(module, args, **kwargs):
            nodes = list(module.graph.nodes)
            inspected['calls'] = [node for node in nodes if node.op == 'call_module'
                                  and str(node.target).startswith('_fury_coarse_conv_')]
            inspected['cats'] = [node for node in nodes if node.target == torch.ops.aten.cat.default]
            inspected['views'] = [node for node in nodes if node.target == torch.ops.aten.view.default]
            inspected['adds'] = [node for node in nodes if node.target == torch.ops.aten.add.Tensor]
            inspected['slices'] = [node for node in nodes if node.target == torch.ops.aten.slice.Tensor]
            return original_export(module, args, **kwargs)

        tiles = forced_tiles if forced_tiles is not None else ([(0, 2), (2, 4)] if tiled else [(0, outputs)])
        planner = (nullcontext() if tiled is None and forced_tiles is None else
                   patch('tplmachine.tcl_conv2d.coarse_output_channel_tiles', return_value=tiles))
        with patch.dict(sys.modules, {'furiosa': package, 'furiosa.torch': sdk}), \
                planner, \
                patch('torch.export.export', side_effect=inspect_export):
            prepared, changes = lower_coarse_spatial_convolutions(exported, arguments, {})
        actual = prepared.module()(*arguments)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.stride(), expected.stride())
        self.assertEqual(prepared.graph_signature.input_specs, input_specs)
        self.assertEqual([spec.kind for spec in prepared.graph_signature.output_specs], output_kinds)
        self.assertEqual(prepared.call_spec.out_spec, output_tree)
        self.assertEqual(len(sources), len(inspected.get('calls', [])))
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        updated = (x, weight*.5, bias*-1)
        torch.testing.assert_close(prepared.module()(*updated), exported.module()(*updated), atol=1e-4, rtol=1e-4)
        return changes, inspected, sources

    def test_biased_tiles_share_one_joined_fp32_bias(self):
        changes, graph, sources = self.lower()
        self.assertEqual(changes[0]['bias_placement'], 'after_channel_concat')
        self.assertEqual(len(graph['calls']), 2)
        self.assertTrue(all(len(node.args) == 2 for node in graph['calls']))
        self.assertTrue(all('    bias:' not in source for source in sources))
        self.assertEqual(len(graph['cats']), 1)
        self.assertEqual(len(graph['views']), 1)
        self.assertEqual(len(graph['adds']), 1)
        self.assertEqual(graph['views'][0].args[1], [1, 4, 1, 1])
        self.assertIs(graph['adds'][0].args[0], graph['cats'][0])
        self.assertIs(graph['adds'][0].args[1], graph['views'][0])
        self.assertEqual(len(graph['slices']), 2)
        self.assertTrue(all(node.args[0].name == 'weight' for node in graph['slices']))

    def test_unbiased_tiles_do_not_add_bias(self):
        changes, graph, _ = self.lower(biased=False)
        self.assertEqual(changes[0]['bias_placement'], 'none')
        self.assertEqual(len(graph['calls']), 2)
        self.assertEqual(graph['views'], [])
        self.assertEqual(graph['adds'], [])

    def test_single_tile_and_depthwise_keep_bias_inside_tcl(self):
        for groups in (1, 2):
            with self.subTest(groups=groups):
                changes, graph, sources = self.lower(tiled=False, groups=groups)
                self.assertEqual(changes[0]['bias_placement'], 'inside_tcl')
                self.assertEqual(len(graph['calls']), 1)
                self.assertEqual(len(graph['calls'][0].args), 3)
                self.assertIn('bias:', sources[0])
                self.assertEqual(graph['views'], [])
                self.assertEqual(graph['adds'], [])

    def test_default_native_pointwise_path_stays_native(self):
        changes, graph, sources = self.lower(tiled=False, kernel=1)
        self.assertEqual(changes, [])
        self.assertEqual(sources, [])
        self.assertEqual(graph, {})

    def test_default_non_power_two_depthwise_pointwise_stays_native(self):
        changes, graph, sources = self.lower(tiled=False, groups=3, kernel=1)
        self.assertEqual(changes, [])
        self.assertEqual(sources, [])
        self.assertEqual(graph, {})

    def test_non_power_two_single_tile_groups_keep_bias_inside(self):
        for channels in (80, 96):
            with self.subTest(channels=channels):
                changes, graph, sources = self.lower(tiled=None, output_channels=channels)
                self.assertEqual(changes[0]['bias_placement'], 'grouped')
                self.assertEqual([group['range'] for group in changes[0]['bias_groups']],
                                 [[0, 64], [64, channels]])
                self.assertTrue(all(group['placement'] == 'inside_tcl' for group in changes[0]['bias_groups']))
                self.assertTrue(all(len(node.args) == 3 for node in graph['calls']))
                self.assertTrue(all('    bias:' in source for source in sources))
                self.assertEqual(len(graph['cats']), 1)
                self.assertEqual(graph['views'], [])
                self.assertEqual(graph['adds'], [])

    def test_mixed_budget_tiles_bias_only_within_their_dyadic_block(self):
        changes, graph, sources = self.lower(output_channels=6, forced_tiles=[(0, 2), (2, 4), (4, 6)])
        self.assertEqual(changes[0]['bias_groups'], [
            {'range': [0, 4], 'placement': 'after_channel_concat'},
            {'range': [4, 6], 'placement': 'inside_tcl'}])
        self.assertEqual([len(node.args) for node in graph['calls']], [2, 2, 3])
        self.assertTrue(all('    bias:' not in source for source in sources[:2]))
        self.assertIn('    bias:', sources[2])
        self.assertEqual(len(graph['cats']), 2)
        self.assertEqual(len(graph['views']), 1)
        self.assertEqual(graph['views'][0].args[1], [1, 4, 1, 1])
        bias_slice = graph['views'][0].args[0]
        self.assertEqual(bias_slice.args[1:], (0, 0, 4))
        self.assertEqual(len(graph['adds']), 1)

    def test_default_non_power_two_pointwise_uses_grouped_tcl(self):
        changes, graph, _ = self.lower(tiled=None, kernel=1, output_channels=6)
        self.assertEqual(changes[0]['output_channel_tiles'], [(0, 4), (4, 6)])
        self.assertEqual(changes[0]['bias_placement'], 'grouped')
        self.assertEqual(len(graph['calls']), 2)
        self.assertEqual(graph['adds'], [])


if __name__ == '__main__':
    unittest.main()
