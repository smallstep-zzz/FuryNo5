import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from tplmachine import execution_plan
from tplmachine.edf_export import EDFExportError
from tplmachine.split_retry import has_split_rule, lower_large_bf16_linears, split_failed_nodes, _bounds


def exported(module, *inputs, decompose=True):
    ep = torch.export.export(module, inputs)
    return ep.run_decompositions({}) if decompose else ep


def named(ep, target):
    return [n.name for n in ep.graph.nodes if n.target == target]


class Pad(torch.nn.Module):
    def forward(self, x):
        return torch.ops.aten.constant_pad_nd.default(x, [1, 1, 0, 1], 0.) * 2  # as convolution row strips emit it


class Pool(torch.nn.Module):
    def forward(self, x):
        return torch.nn.functional.max_pool2d(x, 3, 2, 1)


class Matmul(torch.nn.Module):
    def forward(self, a, b):
        return a @ b


class Transposed(torch.nn.Module):
    def forward(self, x):
        return x.transpose(1, 2).contiguous() * 2


class SplitNodes(unittest.TestCase):
    def check(self, module, inputs, target, level, expect, tol=0, decompose=True):
        ep = exported(module, *inputs, decompose=decompose)
        name, = named(ep, target)
        changes = split_failed_nodes(ep, {name: level})
        self.assertEqual(changes[0]['level'], level)
        self.assertEqual(len(named(ep, target)), expect)
        torch.testing.assert_close(ep.module()(*inputs), module(*inputs), rtol=tol, atol=tol)

    def test_pad_splits_per_side_then_cuts_channels(self):
        x = torch.randn(1, 64, 7, 296)  # left, right and bottom padded: three one-sided pads
        self.check(Pad(), (x,), torch.ops.aten.constant_pad_nd.default, 1, 3, decompose=False)
        self.check(Pad(), (x,), torch.ops.aten.constant_pad_nd.default, 2, 6, decompose=False)
        self.check(Pad(), (x,), torch.ops.aten.constant_pad_nd.default, 3, 12, decompose=False)

    def test_two_sided_pad_on_one_axis_becomes_one_sided_pads(self):
        class Rows(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.constant_pad_nd.default(x, [0, 0, 1, 1], 0.) * 2
        x = torch.randn(1, 16, 160, 162).bfloat16()
        ep = exported(Rows(), x, decompose=False)
        name, = named(ep, torch.ops.aten.constant_pad_nd.default)
        split_failed_nodes(ep, {name: 1})
        pads = [n.args[1] for n in ep.graph.nodes if n.target == torch.ops.aten.constant_pad_nd.default]
        self.assertEqual(pads, [[0, 0, 1, 0], [0, 0, 0, 1]])
        torch.testing.assert_close(ep.module()(x), Rows()(x), rtol=0, atol=0)

    def test_layout_copy_cuts_first_axis(self):
        x = torch.randn(1, 16, 24).bfloat16()
        self.check(Transposed(), (x,), torch.ops.aten.clone.default, 1, 2)
        self.check(Transposed(), (x,), torch.ops.aten.clone.default, 3, 8)

    def test_linear_cuts_token_rows(self):
        x = torch.randn(1, 64, 32)
        layer = torch.nn.Linear(32, 48)
        self.check(layer, (x,), torch.ops.aten.linear.default, 2, 4, tol=1e-5, decompose=False)

    def test_proactive_bf16_affine_keeps_full_reduction_bias_and_output_name(self):
        layer = torch.nn.Linear(32, 64).bfloat16().eval().requires_grad_(False)
        with torch.no_grad():
            layer.weight.copy_(torch.arange(2048).reshape(64, 32).remainder(9).sub(4).bfloat16())
            layer.bias.copy_(torch.arange(64).remainder(5).sub(2).bfloat16())
        op = torch.ops.aten.linear.default
        for token_count, limit, axis in ((16, 16_384, 1), (1, 1024, 2)):
            with self.subTest(token_count=token_count):
                x = torch.arange(token_count * 32).reshape(1, token_count, 32).remainder(7).bfloat16()
                ep = torch.export.export(layer, (x,), strict=False)
                original_name, = named(ep, op)
                with mock.patch('tplmachine.split_retry.BF16_COMPILE_PRODUCTS', limit):
                    record, = lower_large_bf16_linears(ep)
                self.assertEqual(record['axis'], axis)
                self.assertEqual(record['node'], original_name)
                self.assertEqual(record['reduction'], 32)
                self.assertLessEqual(record['max_tile_products'], limit)
                self.assertEqual(len(named(ep, op)), 2)
                self.assertIn(original_name, named(ep, torch.ops.aten.cat.default))
                self.assertTrue(ep.module()(x).is_contiguous())
                torch.testing.assert_close(ep.module()(x), layer(x), rtol=0, atol=0)

    def test_pool_cuts_channels(self):
        x = torch.randn(1, 64, 112, 112).bfloat16()
        self.check(Pool(), (x,), torch.ops.aten.max_pool2d.default, 1, 2, decompose=False)
        self.check(Pool(), (x,), torch.ops.aten.max_pool2d.default, 3, 8, decompose=False)

    def test_matmul_cuts_rows(self):
        a, b = torch.randn(1, 3, 197, 64), torch.randn(1, 3, 64, 197)
        ep = exported(Matmul(), a, b)
        target = next(n.target for n in ep.graph.nodes if n.op == 'call_function')
        self.check(Matmul(), (a, b), target, 2, 4, tol=1e-5)  # CPU BLAS sums cut rows in another order

    def test_rejected_fp32_matmul_pads_to_128_first(self):
        # RF-DETR base window attention: tcc rejects [2,6,101,64]x[2,6,64,101] at any row cut,
        # while the 128-aligned shape compiles. Padding is exact: the extra rows/columns are sliced off.
        a, b = torch.randn(2, 6, 101, 64), torch.randn(2, 6, 64, 101)
        ep = exported(Matmul(), a, b)
        target = next(n.target for n in ep.graph.nodes if n.op == 'call_function')
        name, = named(ep, target)
        split_failed_nodes(ep, {name: 1})
        shapes = [tuple(n.meta['val'].shape) for n in ep.graph.nodes if n.target == target]
        self.assertEqual(shapes, [(2, 6, 128, 128)])
        out = ep.module()(a, b)
        self.assertTrue(out.is_contiguous())
        torch.testing.assert_close(out, Matmul()(a, b), rtol=0, atol=0)

    def test_aligned_fp32_matmul_still_cuts_rows(self):
        a, b = torch.randn(1, 2, 128, 64), torch.randn(1, 2, 64, 128)
        ep = exported(Matmul(), a, b)
        target = next(n.target for n in ep.graph.nodes if n.op == 'call_function')
        self.check(Matmul(), (a, b), target, 1, 2, tol=1e-5)

    def test_conv_cuts_output_channels(self):
        conv = torch.nn.Conv2d(64, 128, 3, 2, 0).bfloat16()  # unpadded: cut output channels only
        x = torch.randn(1, 64, 40, 40).bfloat16()
        self.check(conv, (x,), torch.ops.aten.conv2d.default, 1, 2, decompose=False)
        self.check(conv, (x,), torch.ops.aten.conv2d.default, 3, 8, decompose=False)
        nobias = torch.nn.Conv2d(64, 128, 1, bias=False)
        self.check(nobias, (x.float(),), torch.ops.aten.conv2d.default, 2, 4, tol=1e-5)

    def test_padded_conv_hoists_padding_one_side_at_a_time(self):
        conv = torch.nn.Conv2d(64, 64, 3, 1, 1).bfloat16()
        x = torch.randn(1, 64, 40, 40).bfloat16()
        for level, convs in ((1, 1), (2, 2), (3, 4)):
            ep = exported(conv, x, decompose=False)
            name, = named(ep, torch.ops.aten.conv2d.default)
            split_failed_nodes(ep, {name: level})
            nodes = [n for n in ep.graph.nodes if n.target == torch.ops.aten.conv2d.default]
            self.assertEqual(len(nodes), convs)
            self.assertTrue(all(list(n.args[4]) == [0, 0] for n in nodes))
            pads = [n.args[1] for n in ep.graph.nodes if n.target == torch.ops.aten.constant_pad_nd.default]
            self.assertEqual(sorted(map(tuple, pads)), sorted([(1, 0), (0, 1), (0, 0, 1, 0), (0, 0, 0, 1)] * (len(pads) // 4)))
            torch.testing.assert_close(ep.module()(x), conv(x), rtol=0, atol=0)

    def test_conv_over_value_budget_is_a_split_rejection_and_halves_fit(self):
        from math import prod
        from tplmachine.value_kernels import compile_value
        spec = lambda shape: {'shape': shape, 'dtype': 'bfloat16', 'stride': [prod(shape[i + 1:]) for i in range(len(shape))]}
        attrs = {'stride': [1, 1], 'padding': [0, 0], 'dilation': [1, 1], 'groups': 1}
        specs = [spec([1, 2560, 18, 18]), spec([1280, 2560, 3, 3]), spec([1280])]  # SDXL up-block conv
        with self.assertRaises(EDFExportError) as caught:
            compile_value('conv2d', specs, attrs)
        self.assertTrue(caught.exception.deterministic)
        half = [specs[0], spec([640, 2560, 3, 3]), spec([640])]
        self.assertLessEqual(sum(prod(s['shape']) * 8 for s in half), 128 << 20)

    def test_cut_conv_weights_become_row_block_parameters(self):
        conv = torch.nn.Conv2d(64, 96, 3, 1, 1).bfloat16()
        x = torch.randn(1, 64, 12, 12).bfloat16()
        ep = exported(conv, x, decompose=False)
        name, = named(ep, torch.ops.aten.conv2d.default)
        split_failed_nodes(ep, {name: 3})
        slices = [n for n in ep.graph.nodes if n.target == torch.ops.aten.slice.Tensor
                  and n.args[0].name.startswith('p_')]  # parameters, not the user input
        self.assertEqual(slices, [])
        self.assertEqual(sorted(k for k in ep.state_dict if '__rows_' in k),
                         sorted(f'{p}__rows_{a}_{b}' for p in ('weight', 'bias')
                                for a, b in ((0, 24), (24, 48), (48, 72), (72, 96))))
        torch.testing.assert_close(ep.state_dict['weight__rows_24_48'], conv.weight[24:48], rtol=0, atol=0)
        from tplmachine.checkpoint_binding import model_values
        self.assertIn('weight__rows_24_48', model_values(ep))  # what checkpoint binding reads
        torch.testing.assert_close(ep.module()(x), conv(x), rtol=0, atol=0)

    def test_grouped_conv_is_not_cut(self):
        conv = torch.nn.Conv2d(64, 64, 3, 1, 0, groups=64)
        ep = exported(conv, torch.randn(1, 64, 8, 8), decompose=False)
        name, = named(ep, torch.ops.aten.conv2d.default)
        with self.assertRaisesRegex(ValueError, 'no exact split rule'):
            split_failed_nodes(ep, {name: 1})

    def test_unknown_node_is_reported(self):
        ep = exported(Pad(), torch.randn(1, 2, 3, 4), decompose=False)
        name, = named(ep, torch.ops.aten.mul.Tensor)
        with self.assertRaisesRegex(ValueError, 'no exact split rule'):
            split_failed_nodes(ep, {name: 1})

    def test_has_split_rule_matches_split_failed_nodes(self):
        ep = exported(Pad(), torch.randn(1, 2, 3, 4), decompose=False)
        rules = {str(n.target): has_split_rule(n) for n in ep.graph.nodes if n.op == 'call_function'}
        self.assertTrue(rules['aten.constant_pad_nd.default'])
        self.assertFalse(rules['aten.mul.Tensor'])
        ep = exported(Pool(), torch.randn(1, 4, 8, 8))
        self.assertTrue(any(has_split_rule(n) for n in ep.graph.nodes if n.target == torch.ops.aten.max_pool2d_with_indices.default)
                        or any(has_split_rule(n) for n in ep.graph.nodes if n.target == torch.ops.aten.max_pool2d.default))

    def test_bounds_prefer_multiples_of_eight(self):
        self.assertEqual(_bounds(197, 2), [(0, 104), (104, 197)])
        self.assertEqual(_bounds(7, 2), [(0, 4), (4, 7)])


class RetryLoop(unittest.TestCase):
    def test_levels_rise_until_compile_succeeds_or_eighths(self):
        seen = []

        def once(model, inputs, output, *, split_levels, **options):
            seen.append(dict(split_levels))
            Path(str(output) + '.plan').mkdir()
            if len(seen) < 3:
                error = EDFExportError('TCL_COMPILE_FAILED', 'Inconsistent tensor group offsets')
                error.failed_nodes = ['pad']
                raise error
            return {'ok': True}

        with tempfile.TemporaryDirectory() as d, mock.patch.object(execution_plan, '_export_model_once', once):
            result = execution_plan.export_model(None, (), Path(d) / 'm.fxbx', compile_workers=1)
        self.assertEqual(seen, [{}, {'pad': 1}, {'pad': 2}])
        self.assertEqual(result['split_levels'], {'pad': 2})

        seen.clear()

        def never(model, inputs, output, *, split_levels, **options):
            seen.append(1)
            Path(str(output) + '.plan').mkdir()
            error = EDFExportError('TCL_COMPILE_FAILED', 'x'); error.failed_nodes = ['pad']; raise error

        with tempfile.TemporaryDirectory() as d, mock.patch.object(execution_plan, '_export_model_once', never):
            with self.assertRaises(EDFExportError):
                execution_plan.export_model(None, (), Path(d) / 'm.fxbx')
        self.assertEqual(len(seen), 4)  # whole, halves, quarters, eighths


    def test_budget_stopped_node_without_split_rule_compiles_whole_without_budget(self):
        import os
        seen = []

        def once(model, inputs, output, *, split_levels, **options):
            seen.append((dict(split_levels), os.environ.get('FURYNO5_COMPILE_SPLIT_S')))
            Path(str(output) + '.plan').mkdir()
            if len(seen) == 1:
                error = EDFExportError('TCL_COMPILE_FAILED', 'Compilation failed: compile time budget exceeded (601 > 600 s)')
                error.failed_nodes = ['pad', 'sigmoid']
                error.whole_nodes = ['sigmoid']
                raise error
            return {'ok': True}

        with tempfile.TemporaryDirectory() as d, mock.patch.object(execution_plan, '_export_model_once', once), \
                mock.patch.dict(os.environ, {'FURYNO5_COMPILE_SPLIT_S': '600'}):
            result = execution_plan.export_model(None, (), Path(d) / 'm.fxbx', compile_workers=1)
            self.assertEqual(os.environ['FURYNO5_COMPILE_SPLIT_S'], '600')  # restored after the export
        # pad still splits; sigmoid stays whole and the retry runs without the split time budget
        self.assertEqual(seen, [({}, '600'), ({'pad': 1}, '0')])
        self.assertEqual(result['split_levels'], {'pad': 1})


if __name__ == '__main__':
    unittest.main()


class PerKernelGuardTest(unittest.TestCase):
    def test_export_model_requires_opt_in(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {'FURYNO5_ALLOW_PER_KERNEL': '0'}):
            with self.assertRaisesRegex(RuntimeError, 'build_whole'):
                execution_plan.export_model(None, (), 'x.fxbx')
