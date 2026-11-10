"""CPU graph-admission tests; these do not establish EDF or NPU acceptance."""
from math import prod
import unittest
try:
    import torch
except ImportError:
    torch = None
from tplmachine.graph_layout import collect_layout


@unittest.skipIf(torch is None, 'optional Torch')
class GraphLayout(unittest.TestCase):
    def capture(self, function, x):
        class Model(torch.nn.Module):
            def forward(self, value):
                return function(value)
        ep = torch.export.export(Model(), (x,), strict=False)
        calls = [n for n in ep.graph.nodes if n.op == 'call_function']
        return ep, calls

    def test_composed_layout_dense_final_and_bitexact_cpu_values(self):
        def operation(x):
            expanded = x.unsqueeze(0).expand(2, 4, 8)
            return torch.ops.aten.slice.Tensor(expanded, 1, 1, 3).clone(memory_format=torch.contiguous_format)
        for dtype in (torch.bfloat16, torch.float32, torch.int32):
            with self.subTest(dtype=dtype):
                x = torch.arange(32).reshape(4, 8).to(dtype)
                ep, nodes = self.capture(operation, x)
                found = collect_layout(nodes[0])
                self.assertIs(found['last'], nodes[-1])
                self.assertEqual(found['consumed'], tuple(nodes))
                self.assertEqual([s['op'] for s in found['operations']],
                                 ['unsqueeze', 'expand', 'slice', 'contiguous'])
                self.assertEqual(found['input_spec']['shape'], [4, 8])
                self.assertEqual(found['output_spec']['shape'], [2, 2, 8])
                self.assertEqual(found['output_spec']['stride'], [16, 8, 1])
                self.assertEqual(found['output_spec']['dtype'], str(dtype).removeprefix('torch.'))
                self.assertTrue(torch.equal(ep.module()(x), operation(x)))

    def test_fanout_never_hides_a_noncontiguous_escaping_view(self):
        def operation(x):
            dense = x.unsqueeze(0)
            expanded = dense.expand(2, 4, 8)
            return expanded, expanded.clone(memory_format=torch.contiguous_format)
        _, nodes = self.capture(operation, torch.randn(4, 8))
        found = collect_layout(nodes[0])
        self.assertIs(found['last'], nodes[0])
        self.assertEqual(found['consumed'], (nodes[0],))
        self.assertIsNone(collect_layout(nodes[1]))
        _, nodes = self.capture(lambda x: (x.permute(1, 0), x.permute(1, 0) + 1), torch.randn(4, 8))
        self.assertIsNone(collect_layout(nodes[0]))

    def test_noncontiguous_external_input_is_not_implicitly_packed(self):
        _, nodes = self.capture(lambda x: x.clone(memory_format=torch.contiguous_format), torch.randn(4, 8).t())
        self.assertIsNone(collect_layout(nodes[0]))

    def test_default_clone_preserves_format_and_contiguous_clone_is_explicit(self):
        _, nodes = self.capture(lambda x: x.permute(1, 0).clone(), torch.randn(4, 8))
        self.assertIsNone(collect_layout(nodes[0]))
        _, nodes = self.capture(lambda x: x.permute(1, 0).clone(memory_format=torch.contiguous_format).view(-1),
                                torch.randn(4, 8))
        found = collect_layout(nodes[0])
        self.assertEqual([s['op'] for s in found['operations']], ['permute', 'contiguous', 'view'])
        self.assertEqual(found['output_spec']['shape'], [32])
        _, nodes = self.capture(lambda x: x.clone(), torch.randn(4, 8))
        self.assertEqual(collect_layout(nodes[0])['operations'], [{'op': 'clone'}])

    def test_unsafe_view_reuses_contiguous_view_and_element_count_guards(self):
        operation = lambda x: torch.ops.aten._unsafe_view.default(x, [2, -1])
        for dtype in (torch.bfloat16, torch.float32, torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                x = torch.arange(24).reshape(2, 3, 4).to(dtype)
                ep, nodes = self.capture(operation, x)
                self.assertIs(nodes[0].target, torch.ops.aten._unsafe_view.default)
                found = collect_layout(nodes[0])
                self.assertEqual(found['operations'], [{'op': 'view', 'shape': [2, -1]}])
                self.assertEqual(found['output_spec']['shape'], [2, 12])
                self.assertEqual(found['output_spec']['dtype'], str(dtype).removeprefix('torch.'))
                self.assertTrue(torch.equal(ep.module()(x), operation(x)))
        _, nodes = self.capture(lambda x: torch.ops.aten._unsafe_view.default(x.permute(1, 0), [8, 4]),
                                torch.randn(4, 8))
        self.assertIsNone(collect_layout(nodes[0]))
        self.assertIsNone(collect_layout(nodes[-1]))
        _, nodes = self.capture(lambda x: torch.ops.aten._unsafe_view.default(
            x.permute(1, 0).contiguous(), [32]), torch.randn(4, 8))
        found = collect_layout(nodes[0])
        self.assertEqual([s['op'] for s in found['operations']], ['permute', 'contiguous', 'view'])
        _, nodes = self.capture(operation, torch.randn(2, 3, 4))
        nodes[0].args = (nodes[0].args[0], [23])
        with self.assertRaisesRegex(ValueError, 'preserve element count'):
            collect_layout(nodes[0])

    def test_squeeze_dim_removes_singletons_or_preserves_nonsingleton_values(self):
        for shape, dim, expected in (((2, 1, 3), 1, [2, 3]),
                                     ((2, 1, 3), -2, [2, 3]),
                                     ((2, 3, 4), 1, [2, 3, 4])):
            for dtype in (torch.bfloat16, torch.float32, torch.int32, torch.int64):
                with self.subTest(shape=shape, dim=dim, dtype=dtype):
                    x = torch.arange(prod(shape)).reshape(shape).to(dtype)
                    ep, nodes = self.capture(lambda x: x.squeeze(dim), x)
                    self.assertIs(nodes[0].target, torch.ops.aten.squeeze.dim)
                    found = collect_layout(nodes[0])
                    self.assertEqual(found['operations'], [{'op': 'reshape', 'shape': expected}])
                    self.assertEqual(found['output_spec']['shape'], expected)
                    self.assertEqual(found['output_spec']['dtype'], str(dtype).removeprefix('torch.'))
                    self.assertTrue(torch.equal(ep.module()(x), x.squeeze(dim)))

    def test_squeeze_dim_rejects_unqualified_axes_scalars_and_escaping_views(self):
        _, nodes = self.capture(lambda x: x.squeeze(1), torch.randn(2, 1, 3))
        for dim in (True, 1.0, 3, -4):
            with self.subTest(dim=dim), self.assertRaisesRegex(ValueError, 'static in-range dimension'):
                nodes[0].args = (nodes[0].args[0], dim)
                collect_layout(nodes[0])
        _, nodes = self.capture(lambda x: x.squeeze(0), torch.ones(1))
        with self.assertRaisesRegex(ValueError, 'static integer shape'):
            collect_layout(nodes[0])
        _, nodes = self.capture(lambda x: x.permute(2, 1, 0).squeeze(1), torch.randn(2, 1, 4))
        self.assertIsNone(collect_layout(nodes[0]))
        self.assertIsNone(collect_layout(nodes[-1]))
        _, nodes = self.capture(lambda x: x.permute(2, 1, 0).squeeze(1).view(4, 2), torch.randn(2, 1, 4))
        self.assertIsNone(collect_layout(nodes[0]))

    def test_unsupported_attributes_fail_closed_and_do_not_consume_tail(self):
        _, nodes = self.capture(lambda x: x.unsqueeze(0).clone(memory_format=torch.contiguous_format), torch.randn(4, 8))
        nodes[-1].kwargs = {'memory_format': torch.channels_last}
        found = collect_layout(nodes[0])
        self.assertEqual(found['consumed'], (nodes[0],))
        with self.assertRaisesRegex(ValueError, 'memory_format'):
            collect_layout(nodes[-1])
        _, nodes = self.capture(lambda x: x.view(-1), torch.randn(4, 8))
        nodes[0].kwargs = {'unreviewed': True}
        with self.assertRaisesRegex(ValueError, 'unqualified view attributes'):
            collect_layout(nodes[0])
        _, nodes = self.capture(lambda x: x[:, ::2], torch.randn(4, 8))
        with self.assertRaisesRegex(ValueError, 'unit step'):
            collect_layout(nodes[-1])

    def test_metadata_mismatch_and_limits_do_not_consume_unqualified_nodes(self):
        _, nodes = self.capture(lambda x: x.unsqueeze(0).expand(2, 4, 8).clone(memory_format=torch.contiguous_format),
                                torch.randn(4, 8))
        found = collect_layout(nodes[0], max_ops=2)
        self.assertEqual(found['consumed'], (nodes[0],))
        nodes[-1].meta['val'] = torch.empty(1, dtype=torch.float32)
        found = collect_layout(nodes[0])
        self.assertEqual(found['consumed'], (nodes[0],))
        nodes[0].meta['val'] = torch.empty(1, dtype=torch.int32)
        self.assertIsNone(collect_layout(nodes[0]))

    def test_select_permute_reshape_and_noncanonical_dense_stride(self):
        _, nodes = self.capture(lambda x: x.select(0, 1).permute(1, 0).reshape(2, 16), torch.randn(2, 4, 8))
        found = collect_layout(nodes[0])
        self.assertEqual(found['output_spec']['shape'], [2, 16])
        self.assertEqual([s['op'] for s in found['operations']], ['select', 'permute', 'reshape'])
        _, nodes = self.capture(lambda x: x.permute(1, 0), torch.randn(1, 8))
        self.assertTrue(nodes[0].meta['val'].is_contiguous())
        self.assertEqual(collect_layout(nodes[0])['output_spec']['stride'],[1,1])

    def test_value_bound_includes_intermediate_expansion_without_allocating_it(self):
        _, nodes = self.capture(lambda x: x.unsqueeze(0).expand(2, 4, 8), torch.randn(4, 8))
        self.assertIsNone(collect_layout(nodes[0], max_value_bytes=16))
        _, nodes = self.capture(lambda x: x.unsqueeze(0).expand(16, 2, 2).select(0, 0), torch.randn(2, 2))
        found = collect_layout(nodes[0], max_value_bytes=32)
        self.assertEqual(found['consumed'], (nodes[0],))
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'max_value_bytes'):
                collect_layout(nodes[0], max_value_bytes=invalid)


if __name__ == '__main__':
    unittest.main()


@unittest.skipIf(torch is None,'optional PyTorch')
class IndexLayoutRules(unittest.TestCase):
    def test_int64_slice_allows_singleton_stride_equivalence(self):
        class Slice(torch.nn.Module):
            def forward(self,x):return x[:,:16]
        ep=torch.export.export(Slice(),(torch.arange(512).reshape(1,512),),strict=False)
        node=next(n for n in ep.graph.nodes if n.op=='call_function')
        found=collect_layout(node)
        self.assertIsNotNone(found);self.assertEqual(found['output_spec']['stride'],[16,1])
        self.assertEqual(found['input_spec']['dtype'],'int64')
    def test_transpose_collects_with_its_contiguous_boundary(self):
        class Transpose(torch.nn.Module):
            def forward(self,x):return x.reshape(2,8).transpose(0,1).contiguous()
        ep=torch.export.export(Transpose(),(torch.arange(16),),strict=False)
        node=next(n for n in ep.graph.nodes if n.op=='call_function')
        found=collect_layout(node)
        self.assertEqual([o['op'] for o in found['operations']],['reshape','permute','contiguous'])
        self.assertEqual(found['output_spec']['shape'],[8,2])
