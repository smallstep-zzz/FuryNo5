import importlib
import os
import sys
import unittest
from unittest.mock import patch

import tplmachine.coarse_scalars as coarse_scalars


class CoarseScalarImportTests(unittest.TestCase):
    def test_import_does_not_require_torch(self):
        with patch.dict(sys.modules, {'torch': None}):
            importlib.reload(coarse_scalars)

    def spec(self, shape, dtype='float32'):
        from tplmachine.tcl_layout import _strides
        return dict(shape=list(shape), stride=list(_strides(shape)), dtype=dtype)

    def test_existing_pointwise_template_zero_dim_scalar_and_operand_order(self):
        specs = [self.spec((1, 2, 400, 400)), self.spec(())]
        source = coarse_scalars.build_coarse_scalar_mul(specs)
        from tplmachine.pointwise_rules import build_pointwise
        self.assertEqual(source, build_pointwise('mul', [specs[0], self.spec((1,))]).dsl)
        self.assertIn('p0: [A0, A1, A2, A3]/f32', source)
        self.assertIn('b1: []/f32 = reshape(p1)', source)
        self.assertIn('%2 = ve.exec(%0 * %1)', source)
        self.assertIn('%2 = ve.exec(%1 * %0)', coarse_scalars.build_coarse_scalar_mul(specs, scalar_first=True))
        self.assertNotIn('full(', source)

    def test_template_rejects_unqualified_specs(self):
        good = [self.spec((1, 2, 4, 4)), self.spec(())]
        bad = [[self.spec((1, 2, 4, 4), 'float16'), good[1]],
               [good[0], self.spec((), 'float64')],
               [self.spec((1, 1, 1, 1, 2)), good[1]],
               [self.spec((2, 4, 4)), self.spec((1, 1, 1, 1))],
               [good[0], self.spec((2,))],
               [dict(good[0], requires_grad=True), good[1]],
               [dict(good[0], stride=[32, 16, 1, 4]), good[1]],
               [self.spec((1, 1)), good[1]],
               [self.spec((1 << 24,)), good[1]]]
        for specs in bad:
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                coarse_scalars.build_coarse_scalar_mul(specs)

    def test_division_reuses_fp32_template_without_reciprocal_rewrite(self):
        from tplmachine.pointwise_rules import build_pointwise
        tensor, scalar = self.spec((1, 2, 8400)), self.spec((1,))
        for reverse in (False, True):
            ordered=[scalar,tensor] if reverse else [tensor,scalar]
            source=coarse_scalars.build_coarse_scalar_pointwise('div',[tensor,scalar],scalar_first=reverse)
            self.assertEqual(source,build_pointwise('div',ordered).dsl)
            self.assertIn(' / ',source)
            self.assertNotIn(' * ',source)
        with self.assertRaises(ValueError):
            coarse_scalars.build_coarse_scalar_pointwise('add',[tensor,scalar])


@unittest.skipUnless(os.environ.get('FURY_TEST_TORCH') == '1', 'explicit Torch oracle opt-in')
class CoarseScalarTorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.set_num_threads(2)

    def export(self, x, scale, reverse=False):
        torch = self.torch

        class Multiply(torch.nn.Module):
            def forward(self, x, scale):
                return scale * x if reverse else x * scale

        return torch.export.export(Multiply(), (x, scale), strict=False)

    def assert_bits_equal(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(self.torch.equal(actual.contiguous().view(self.torch.int32),
                                         expected.contiguous().view(self.torch.int32)))

    def input(self):
        return self.torch.tensor([-0., 0., -4., 4., 1., -1., 1e-30, -1e-30]*4).reshape(1, 2, 4, 4)

    def test_dynamic_scalars_preserve_bits_signed_zero_and_bindings(self):
        torch = self.torch
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                x = self.input()
                scale = torch.full((1, 1, 1, 1), .25)
                exported = self.export(x, scale, reverse)
                original_names = [node.name for node in exported.graph.nodes]
                signature = repr(exported.graph_signature)
                original_nodes = list(exported.graph.nodes)
                metadata = [(node, node.meta.get('val')) for node in original_nodes]
                snapshots = [(value, value.clone(), value.stride(), value.storage_offset()) for value in (x, scale)]
                cases = [torch.full_like(scale, value) for value in (.25, -1., 0.)]
                expected = [exported.module()(x, value).clone() for value in cases]
                self.assertEqual(coarse_scalars.normalize_singleton_pointwise_scalars(exported), 1)
                self.assertEqual(repr(exported.graph_signature), signature)
                self.assertEqual([node.name for node in exported.graph.nodes if node in original_nodes], original_names)
                for node, value in metadata:
                    self.assertIs(node.meta.get('val'), value)
                view = next(node for node in exported.graph.nodes if node.target == torch.ops.aten.view.default)
                self.assertEqual(view.args[1], [])
                for value, result in zip(cases, expected, strict=True):
                    self.assert_bits_equal(exported.module()(x, value), result)
                for original, clone, stride, offset in snapshots:
                    self.assert_bits_equal(original, clone)
                    self.assertEqual(original.stride(), stride)
                    self.assertEqual(original.storage_offset(), offset)
                self.assertEqual(coarse_scalars.normalize_singleton_pointwise_scalars(exported), 0)

    def test_rejects_mixed_dtype_rank_expansion_and_nonscalars(self):
        torch = self.torch
        cases = [
            (self.input(), torch.full((1, 1, 1, 1), .25, dtype=torch.float64)),
            (self.input().half(), torch.full((1, 1, 1, 1), .25)),
            (self.input(), torch.full((1, 1, 1, 1), .25, dtype=torch.float16)),
            (self.input()[0], torch.full((1, 1, 1, 1), .25)),
            (self.input(), torch.tensor(.25)),
            (self.input(), self.input()),
            (self.input(), torch.full((1, 1, 1, 1), .25, requires_grad=True)),
        ]
        for x, scale in cases:
            with self.subTest(x_shape=x.shape, scalar_shape=scale.shape, dtype=scale.dtype):
                exported = self.export(x, scale)
                source = exported.graph_module.code
                self.assertEqual(coarse_scalars.normalize_singleton_pointwise_scalars(exported), 0)
                self.assertEqual(exported.graph_module.code, source)

    def test_metadata_mismatch_leaves_no_inserted_view(self):
        torch = self.torch
        exported = self.export(self.input(), torch.full((1, 1, 1, 1), .25))
        mul = next(node for node in exported.graph.nodes if node.target == torch.ops.aten.mul.Tensor)
        original = mul.meta['val']
        with original.fake_mode:
            mul.meta['val'] = original.transpose(-1, -2)
        names = [node.name for node in exported.graph.nodes]
        source = exported.graph_module.code
        self.assertEqual(coarse_scalars.normalize_singleton_pointwise_scalars(exported), 0)
        self.assertEqual([node.name for node in exported.graph.nodes], names)
        self.assertEqual(exported.graph_module.code, source)

    def test_coarse_lowering_dynamic_zero_dim_and_ranked_scalars(self):
        import types
        torch = self.torch

        class MockTclModule(torch.nn.Module):
            """CPU rewrite oracle only; does not interpret or admit TCL."""
            def __init__(self, source):
                super().__init__()
                self.scalar_first = '%2 = ve.exec(%1 * %0)' in source

            def forward(self, first, second):
                if self.scalar_first:
                    return (first.reshape(())*second,)
                return (first*second.reshape(()),)

        package = types.ModuleType('furiosa')
        package.__path__ = []
        sdk = types.ModuleType('furiosa.torch')
        sdk.TclModule = MockTclModule
        package.torch = sdk
        for shape in ((), (1, 1, 1, 1)):
            for reverse in (False, True):
                with self.subTest(shape=shape, reverse=reverse):
                    x, scale = self.input(), torch.full(shape, .25)
                    exported = self.export(x, scale, reverse)
                    signature = repr(exported.graph_signature)
                    cases = [torch.full_like(scale, value) for value in (.25, -1., 0.)]
                    expected = [exported.module()(x, value).clone() for value in cases]
                    with patch.dict(sys.modules, {'furiosa': package, 'furiosa.torch': sdk}):
                        prepared, changes = coarse_scalars.lower_coarse_scalar_muls(exported, (x, scale), {})
                    self.assertEqual(len(changes), 1)
                    self.assertEqual(changes[0]['scalar_first'], reverse)
                    self.assertEqual(changes[0]['original_scalar_shape'], list(shape))
                    self.assertEqual(repr(prepared.graph_signature), signature)
                    for value, result in zip(cases, expected, strict=True):
                        self.assert_bits_equal(prepared.module()(x, value), result)
                    self.assert_bits_equal(scale, torch.full_like(scale, .25))

    def test_coarse_lowering_rejects_mixed_rank_expanding_and_two_scalar(self):
        torch = self.torch
        for x, scale in ((self.input(), torch.tensor(.25, dtype=torch.float64)),
                         (self.input().half(), torch.tensor(.25)),
                         (self.input()[0], torch.ones(1, 1, 1, 1)),
                         (torch.ones(1), torch.tensor(.25))):
            exported = self.export(x, scale)
            prepared, changes = coarse_scalars.lower_coarse_scalar_muls(exported, (x, scale), {})
            self.assertIs(prepared, exported)
            self.assertEqual(changes, [])

    def test_division_rewrite_keeps_dynamic_denominator_and_reverse_order(self):
        import types
        torch=self.torch

        class Divide(torch.nn.Module):
            def __init__(self,reverse):super().__init__();self.reverse=reverse
            def forward(self,x,scale):return scale/x if self.reverse else x/scale

        class CpuDivisionOracle(torch.nn.Module):
            def __init__(self,source):super().__init__();self.reverse='%1 / %0' in source
            def forward(self,a,b):
                return (a.reshape(())/b,) if self.reverse else (a/b.reshape(()),)

        sdk=types.ModuleType('furiosa.torch');sdk.TclModule=CpuDivisionOracle
        package=types.ModuleType('furiosa');package.__path__=[];package.torch=sdk
        x=self.input()
        for reverse in (False,True):
            for shape in ((),(1,1,1)):
                scale=torch.full(shape,2.)
                original=torch.export.export(Divide(reverse),(x,scale),strict=False)
                with patch.dict(sys.modules,{'furiosa':package,'furiosa.torch':sdk}):
                    prepared,changes=coarse_scalars.lower_coarse_scalar_pointwise(original,(x,scale),{})
                self.assertEqual(len(changes),1)
                self.assertEqual(changes[0]['operation'],'div')
                self.assertEqual(changes[0]['scalar_first'],reverse)
                for scalar in (2.,-2.,.125,0.):
                    value=torch.full_like(scale,scalar)
                    actual,expected=prepared.module()(x,value),original.module()(x,value)
                    torch.testing.assert_close(actual,expected,atol=0,rtol=0,equal_nan=True)
                    mask=~torch.isnan(expected)
                    self.assert_bits_equal(actual[mask],expected[mask])


if __name__ == '__main__':
    unittest.main()
