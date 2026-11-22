from types import SimpleNamespace
from importlib.util import find_spec
import unittest
from unittest.mock import patch

from tplmachine.fp32_contraction import build_fp32_contraction, compile_fp32_contraction, lower_fp32_linears
from tplmachine.tcl_layout import _strides


def spec(shape, dtype='float32'):
    return {'shape':list(shape),'stride':list(_strides(shape)),'dtype':dtype}


class FP32ContractionTests(unittest.TestCase):
    @unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
    def test_materialized_tiles_keep_full_k_output_abi_and_are_idempotent(self):
        import torch
        from tplmachine.fp32_contraction import lower_materialized_fp32_contractions
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.edf_export import bind_exported

        class Contract(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        for shapes in (((1,6,145,145),(1,6,145,64)), ((677,384),(384,32)),
                       ((3,65,129),(3,129,64)), ((1,1,288,64),(1,1,64,580)),
                       ((2,6,101,64),(2,6,64,101))):
            with self.subTest(shapes=shapes):
                inputs = tuple(torch.randn(s, generator=torch.Generator().manual_seed(91)) for s in shapes)
                ep = capture_for_export(Contract().eval(), inputs)
                change, = lower_materialized_fp32_contractions(ep)
                self.assertEqual(change['reduction_size'], shapes[0][-1])
                self.assertFalse(lower_materialized_fp32_contractions(ep))
                bind_exported(ep, inputs)
                mm = [node for node in ep.graph.nodes if node.target == torch.ops.aten.mm.default]
                self.assertTrue(mm)
                self.assertEqual({tuple(node.args[0].meta['val'].shape) for node in mm},
                                 {(32,change['padded_reduction_size'])})
                self.assertGreaterEqual(change['padded_reduction_size'], shapes[0][-1])
                for scale in (.125, 1., 8.):
                    pair = tuple(x*scale for x in inputs)
                    actual, expected = ep.module()(*pair), Contract()(*pair)
                    self.assertEqual(actual.stride(), expected.stride())
                    torch.testing.assert_close(actual/scale**2, expected/scale**2, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
    def test_materialized_policy_preserves_small_fused_and_non_dense_routes(self):
        import torch
        from tplmachine.fp32_contraction import lower_materialized_fp32_contractions
        from tplmachine.graph_capture import capture_for_export

        class Contract(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        pairs = [(torch.randn(7,9),torch.randn(9,5)),
                 (torch.randn(128,384),torch.randn(384,32)),
                 (torch.randn(64,64),torch.randn(64,677)),
                 (torch.randn(677,384),torch.randn(384,24)),
                 (torch.randn(384,677).t(),torch.randn(384,32)),
                 (torch.randn(677,384).bfloat16(),torch.randn(384,32).bfloat16()),
                 (torch.randn(3,145,145),torch.randn(1,145,64))]
        for pair in pairs:
            ep = capture_for_export(Contract().eval(), pair)
            before = str(ep.graph)
            self.assertEqual(lower_materialized_fp32_contractions(ep), [])
            self.assertEqual(str(ep.graph), before)

    @unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
    def test_irregular_large_rows_keep_full_reduction_and_use_aligned_tail(self):
        import torch
        from tplmachine.graph_capture import capture_for_export

        layer = torch.nn.Linear(384, 384).eval().requires_grad_(False)
        value = torch.randn(1, 197, 384)
        graph = capture_for_export(layer, (value,))
        change, = lower_fp32_linears(graph)
        self.assertEqual(change['row_tiles'], [64, 64, 64, 5])
        mm = [n for n in graph.graph.nodes if n.target == torch.ops.aten.mm.default]
        self.assertEqual({tuple(n.args[0].meta['val'].shape) for n in mm}, {(64, 384)})
        torch.testing.assert_close(graph.module()(value), layer(value), atol=2e-6, rtol=3e-5)

    @unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
    def test_large_batch_tiles_preserve_complete_reduction(self):
        import torch
        from tplmachine.fp32_contraction import lower_oversized_fp32_batches
        from tplmachine.graph_capture import capture_for_export

        class Contract(torch.nn.Module):
            def forward(self, a, b):
                return a @ b

        generator = torch.Generator().manual_seed(91)
        a = torch.randn(1, 32, 64, 128, generator=generator) / 8
        b = torch.randn(1, 32, 128, 128, generator=generator) / 8
        model = Contract().eval()
        ep = capture_for_export(model, (a,b))
        change, = lower_oversized_fp32_batches(ep)
        self.assertEqual(change['axis'], 1)
        self.assertEqual(change['tiles'], [16,16])
        torch.testing.assert_close(ep.module()(a,b), model(a,b), atol=0, rtol=0)

    def test_aligned_geometry_uses_public_vector_contraction_without_downcast(self):
        for batch in ((),(2,),(1,16),(1,16,1)):
            p=build_fp32_contraction([spec(batch+(64,128)),spec(batch+(128,64))])
            self.assertEqual(p.shape,batch+(64,64))
            self.assertEqual(p.strategy,'fused')
            self.assertIn('tk.EinsumByVe',p.dsl)
            self.assertIn('+ t[K]',p.dsl)
            self.assertNotIn('bf16',p.dsl)
            self.assertNotIn('Dpe',p.dsl)
            self.assertNotIn('to_',p.dsl)

    def test_irregular_geometry_materializes_axes_before_vector_reduction(self):
        p=build_fp32_contraction([spec((1,2,3,4)),spec((1,2,4,5))])
        self.assertEqual(p.shape,(1,2,3,5))
        self.assertEqual(p.strategy,'materialized')
        self.assertEqual(p.dsl.count('tk.TensorOperation('),3)
        self.assertIn('tk.ReduceByVe',p.dsl)
        self.assertIn('right: [B0, B1, N, K]/f32',p.dsl)
        self.assertEqual(build_fp32_contraction([spec((8,8)),spec((8,8))],{'strategy':'materialized'}).strategy,'materialized')

    @unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
    def test_linear_rewrite_preserves_output_binding_and_excludes_bf16(self):
        import torch
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export

        for dtype in (torch.float32, torch.bfloat16):
            model = torch.nn.Linear(16, 24, dtype=dtype).eval().requires_grad_(False)
            inputs = (torch.randn((2, 4, 16), dtype=dtype),)
            expected = model(*inputs)
            ep = capture_for_export(model, inputs)
            changes = lower_fp32_linears(ep)
            self.assertEqual(len(changes), int(dtype == torch.float32))
            bind_exported(ep, inputs)
            actual = ep.module()(*inputs)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)

    @unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
    def test_oversized_linear_tiles_output_and_preserves_tail_bias_and_stride(self):
        import torch
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export

        model = torch.nn.Linear(1024, 513).eval().requires_grad_(False)
        x = torch.randn((1, 40, 1024), generator=torch.Generator().manual_seed(4))
        ep = capture_for_export(model, (x,))
        change, = lower_fp32_linears(ep)
        self.assertEqual(change['tiles'], [128, 128, 128, 128, 1])
        self.assertEqual(change['padded_rows'], 64)
        bind_exported(ep, (x,))
        actual, expected = ep.module()(x), model(x)
        self.assertEqual(actual.stride(), expected.stride())
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-5)

    def test_rejects_unsupported_precision_broadcast_stride_and_budget(self):
        cases=[([],{}),([spec((8,8))],{}),
               ([spec((8,8),'bfloat16'),spec((8,8))],{}),
               ([spec((8,8)),spec((4,8))],{}),
               ([spec((2,8,8)),spec((1,8,8))],{}),
               ([spec((8,8))|{'stride':[1,8]},spec((8,8))],{}),
               ([spec((True,8)),spec((8,8))],{}),
               ([spec((0,8)),spec((8,8))],{}),
               ([spec((1,)*6),spec((1,)*6)],{}),
               ([spec((4096,4096)),spec((4096,4096))],{}),
               ([spec((8,8)),spec((8,8))],{'strategy':'unknown'}),
               ([spec((8,8)),spec((8,8))],{'dtype':'bfloat16'})]
        for specs,attrs in cases:
            with self.subTest(specs=specs,attrs=attrs),self.assertRaises(ValueError):
                build_fp32_contraction(specs,attrs)

    def test_compile_contract_records_fp32_vector_strategy_and_uses_existing_compiler(self):
        specs=[spec((8,16)),spec((16,8))];token=object()
        with patch('tplmachine.tcl_compiler.compile_source',return_value=SimpleNamespace(contract=token)) as compile:
            actual=compile_fp32_contraction(specs,artifact_root='private')
        self.assertIs(actual,token)
        source,contract=compile.call_args.args
        self.assertEqual(source,build_fp32_contraction(specs).dsl)
        identity=contract['source_identity']
        self.assertEqual((identity['input_dtype'],identity['accumulator_dtype'],identity['compute_engine'],identity['strategy']),
                         ('float32','float32','vector','fused'))
        self.assertEqual(contract['outputs'][0]['shape'],[8,8])
        self.assertEqual(compile.call_args.kwargs,{'artifact_root':'private'})


if __name__=='__main__':unittest.main()
