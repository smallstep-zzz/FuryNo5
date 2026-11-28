"""CPU graph-admission tests; these do not establish EDF or NPU acceptance."""
from math import prod
import unittest
try:
    import torch
except ImportError:
    torch = None
from tplmachine.graph_layout import collect_layout,layout_boundary_reason,layout_frontier_reason
from tplmachine.tcl_layout import build_layout


@unittest.skipIf(torch is None, 'optional Torch')
class GraphLayout(unittest.TestCase):
    def capture(self, function, x):
        class Model(torch.nn.Module):
            def forward(self, value):
                return function(value)
        ep = torch.export.export(Model(), (x,), strict=False)
        calls = [n for n in ep.graph.nodes if n.op == 'call_function']
        return ep, calls

    def test_reshape_that_copies_an_offset_slice_is_a_proven_layout(self):
        # YOLO26n attention: the k/v half of a split is not viewable, so reshape copies to offset 0.
        value = torch.randn(1, 2, 8, 6).to(torch.bfloat16)
        exported, nodes = self.capture(lambda x: x[:, :, 4:].reshape(1, 8, 6) * 2, value)
        reshape = next(n for n in nodes if 'reshape' in str(n.target) or 'view' in str(n.target))
        self.assertNotEqual(reshape.args[0].meta['val'].storage_offset(), 0)
        self.assertIsNone(layout_boundary_reason(reshape))

    def test_numpy_t_layout_uses_the_existing_permutation(self):
        value = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
        exported, nodes = self.capture(lambda x: torch.ops.aten.numpy_T.default(x).contiguous(), value)
        layout = collect_layout(nodes[0])
        self.assertEqual(layout['operations'][0], {'op': 'permute', 'dims': [2, 1, 0]})
        self.assertEqual(layout['output_spec']['shape'], [4, 3, 2])
        torch.testing.assert_close(exported.module()(value), value.permute(2, 1, 0).contiguous())

    def test_static_tile_composes_with_a_strided_layout(self):
        def operation(x):
            return x.transpose(0, 1).tile((2, 3)).transpose(0, 1).contiguous()

        value = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        exported, nodes = self.capture(operation, value)
        region = collect_layout(nodes[0])
        self.assertEqual([op['op'] for op in region['operations']],
                         ['permute', 'tile', 'permute', 'contiguous'])
        self.assertEqual(region['output_spec']['shape'], [12, 12])
        torch.testing.assert_close(exported.module()(value), operation(value), atol=0, rtol=0)

    def test_static_repeat_interleave_closes_branches_after_transpose(self):
        from tplmachine.graph_capture import capture_for_export

        class SplitHeads(torch.nn.Module):
            def forward(self, value):
                q, k, v = value.transpose(1, 2).split([256, 256, 512], dim=-1)
                shape = (1, 7, -1, 128)
                return (q.reshape(shape).repeat_interleave(2, dim=2),
                        k.reshape(shape).repeat_interleave(2, dim=2),
                        v.reshape(shape).float().contiguous())

        x = torch.arange(7168, dtype=torch.bfloat16).view(1, 1024, 7)
        model = SplitHeads()
        ep = capture_for_export(model, (x,))
        transpose = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.transpose.int)
        self.assertIsNotNone(collect_layout(transpose))
        region = next(collect_layout(n) for n in ep.graph.nodes
                      if n.op == 'call_function' and n.target == torch.ops.aten.slice.Tensor)
        self.assertIn('gather(', build_layout(region['input_spec']['shape'], 'bfloat16',
                                              region['operations']).dsl)
        for got, expected in zip(ep.module()(x), model(x)):
            torch.testing.assert_close(got, expected, atol=0, rtol=0)

    def test_permute_unbind_moves_select_to_each_branch(self):
        from tplmachine.graph_capture import normalize_static_splits

        def operation(x):
            return tuple(t.contiguous() for t in x.permute(2, 0, 3, 1, 4).unbind())

        value = torch.arange(192, dtype=torch.float32).reshape(2, 4, 3, 2, 4)
        exported, _ = self.capture(operation, value)
        self.assertEqual(normalize_static_splits(exported), 1)
        nodes = [node for node in exported.graph.nodes if node.target is torch.ops.aten.select.int]
        self.assertEqual([node.args[1:] for node in nodes], [(2, 0), (2, 1), (2, 2)])
        for node in nodes:
            self.assertEqual([op['op'] for op in collect_layout(node)['operations']],
                             ['select', 'permute', 'contiguous'])
        torch.testing.assert_close(exported.module()(value), operation(value), atol=0, rtol=0)

    def test_type_as_is_only_removed_when_dtype_and_device_are_unchanged(self):
        from tplmachine.graph_capture import capture_for_export

        class Cast(torch.nn.Module):
            def forward(self, x, template):
                return -x.type_as(template)

        model = Cast()
        value = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        for dtype in (torch.float32, torch.bfloat16):
            template = torch.empty(1, dtype=dtype)
            exported = capture_for_export(model, (value, template))
            targets = {node.target for node in exported.graph.nodes}
            self.assertEqual(torch.ops.aten.type_as.default in targets, dtype != value.dtype)
            torch.testing.assert_close(exported.module()(value, template), model(value, template), atol=0, rtol=0)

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

    def test_value_consumer_packing_preserves_channels_last_output_abi(self):
        from tplmachine.graph_capture import materialize_value_inputs

        def operation(x):
            return x.permute(0, 3, 1, 2).relu()

        x = torch.randn(1, 4, 6, 3)
        expected = operation(x)
        self.assertTrue(expected.is_contiguous(memory_format=torch.channels_last))
        self.assertFalse(expected.is_contiguous())
        exported, (permute, relu) = self.capture(operation, x)
        materialize_value_inputs(exported)
        self.assertIs(relu.args[0], permute)
        self.assertEqual(permute.meta['tclmachine_layout_skip_reason'], 'escaping_output_layout')
        self.assertEqual(relu.meta['val'].stride(), expected.stride())
        actual = exported.module()(x)
        self.assertEqual(actual.stride(), expected.stride())
        torch.testing.assert_close(actual, expected)

        exported, (permute, relu, _) = self.capture(lambda x: operation(x).contiguous(), x)
        materialize_value_inputs(exported)
        self.assertEqual(relu.args[0].meta['tclmachine_layout_boundary']['source'], permute.name)
        actual = exported.module()(x)
        self.assertTrue(actual.is_contiguous())
        torch.testing.assert_close(actual, expected)

    def test_channels_last_resize_packs_only_at_a_qualified_value_boundary(self):
        from tplmachine.graph_capture import materialize_value_inputs

        def resize(x, align_corners=False):
            return torch.ops.aten.upsample_bilinear2d.vec(x, [7, 9], align_corners, None)

        def strided(x):
            return x.permute(0, 3, 1, 2)

        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.randn(1, 4, 6, 8).to(dtype)
                expected = resize(strided(x))
                exported, (permute, resized) = self.capture(lambda value: resize(strided(value)), x)
                materialize_value_inputs(exported)
                self.assertIs(resized.args[0], permute)
                self.assertEqual(permute.meta['tclmachine_layout_skip_reason'], 'escaping_output_layout')
                self.assertEqual(exported.module()(x).stride(), expected.stride())

                exported, (permute, resized, _) = self.capture(
                    lambda value: resize(strided(value)).contiguous(), x)
                materialize_value_inputs(exported)
                self.assertEqual(resized.args[0].meta['tclmachine_layout_boundary']['source'], permute.name)
                self.assertTrue(resized.meta['val'].is_contiguous())
                actual = exported.module()(x)
                self.assertTrue(actual.is_contiguous())
                bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
                self.assertTrue(torch.equal(actual.view(bits), expected.view(bits)))

        def resize_with_escaping_view(value):
            view = strided(value)
            return view, resize(view).contiguous()

        exported, (permute, resized, _) = self.capture(resize_with_escaping_view, x)
        materialize_value_inputs(exported)
        self.assertIs(resized.args[0], permute)
        escaped, _ = exported.module()(x)
        self.assertEqual(escaped.stride(), strided(x).stride())
        self.assertEqual(escaped.untyped_storage().data_ptr(), x.untyped_storage().data_ptr())

        exported, (permute, resized, _) = self.capture(
            lambda value: resize(strided(value), align_corners=True).contiguous(), x)
        materialize_value_inputs(exported)
        self.assertIs(resized.args[0], permute)
        self.assertEqual(permute.meta['tclmachine_layout_skip_reason'], 'unqualified_bilinear_layout')

    def test_shared_channel_permute_packs_resize_after_dense_view_chain_collapses(self):
        from tplmachine.graph_capture import materialize_value_inputs

        def operation(x):
            channels = (x + 1.0).permute(0, 3, 1, 2)
            flattened = channels.view(1, 4, 15).transpose(1, 2)
            resized = torch.ops.aten.upsample_bilinear2d.vec(channels, [6, 10], False, None)
            return flattened + 2.0, resized.contiguous() + torch.ones(1, 4, 6, 10)

        x = torch.arange(60, dtype=torch.float32).reshape(1, 3, 5, 4)
        ep, _ = self.capture(operation, x)
        materialize_value_inputs(ep)
        resize = next(n for n in ep.graph.nodes if n.target == torch.ops.aten.upsample_bilinear2d.vec)
        views = [n for n in ep.graph.nodes if n.target == torch.ops.aten.view.default]
        self.assertEqual(len(views), 1)
        self.assertEqual(views[0].args[1], [1, 15, 4])
        self.assertEqual(views[0].args[0].target, torch.ops.aten.add.Tensor)
        self.assertIn('tclmachine_layout_boundary', resize.args[0].meta)
        self.assertTrue(resize.meta['val'].is_contiguous())
        # The terminal view is internal; eager kernels can use different
        # strides for its size-one axis than the exporter fake metadata.
        for actual, expected in zip(ep.module()(x), operation(x)):
            torch.testing.assert_close(actual, expected)
            self.assertEqual(tuple(s for n, s in zip(actual.shape, actual.stride()) if n > 1),
                             tuple(s for n, s in zip(expected.shape, expected.stride()) if n > 1))

    def test_dense_view_collapse_preserves_existing_aliases(self):
        from tplmachine.graph_capture import collapse_dense_view_chains

        def operation(x):
            channels = x.permute(0, 3, 1, 2)
            return channels, channels.view(1, 4, 15).transpose(1, 2) + 2.0

        x = torch.arange(60, dtype=torch.float32).reshape(1, 3, 5, 4)
        ep, _ = self.capture(operation, x)
        self.assertEqual(collapse_dense_view_chains(ep), 1)
        self.assertEqual(collapse_dense_view_chains(ep), 0)
        for index, (actual, expected) in enumerate(zip(ep.module()(x), operation(x))):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            if index == 0:
                self.assertEqual(actual.stride(), expected.stride())
                self.assertEqual(actual.data_ptr(), x.data_ptr())

        ep, _ = self.capture(lambda value: value.permute(0, 3, 1, 2).view(1, 4, 15).transpose(1, 2), x)
        self.assertEqual(collapse_dense_view_chains(ep), 0)
        self.assertEqual(ep.module()(x).stride(), (4, 4, 1))

    def test_exact_private_empty_overwrite_becomes_clone(self):
        from tplmachine.graph_capture import eliminate_overwritten_empty

        def operation(x):
            empty = torch.empty((3, 4), dtype=torch.float32)
            return torch.ops.aten.copy.default(empty, x)

        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        ep, (_, copied) = self.capture(operation, x)
        self.assertEqual(eliminate_overwritten_empty(ep), 1)
        self.assertEqual(copied.target, torch.ops.aten.clone.default)
        actual = ep.module()(x)
        torch.testing.assert_close(actual, operation(x), rtol=0, atol=0)
        self.assertNotEqual(actual.data_ptr(), x.data_ptr())
        self.assertFalse(any(n.target == torch.ops.aten.empty.memory_format for n in ep.graph.nodes))

        def broadcasted(value):
            return torch.ops.aten.copy.default(torch.empty((3, 4), dtype=torch.float32), value[:1])

        ep, _ = self.capture(broadcasted, x)
        self.assertEqual(eliminate_overwritten_empty(ep), 0)

        def shared(value):
            empty = torch.empty((3, 4), dtype=torch.float32)
            return empty, torch.ops.aten.copy.default(empty, value)

        ep, _ = self.capture(shared, x)
        self.assertEqual(eliminate_overwritten_empty(ep), 0)

    def test_failed_stride_propagation_rolls_back_the_packing_transaction(self):
        from tplmachine.graph_capture import materialize_value_inputs

        def operation(x):
            source = x.permute(0, 3, 1, 2)
            resized = torch.ops.aten.upsample_bilinear2d.vec(source, [7, 9], False, None)
            # The dtype-reinterpretation overload requires a unit last stride,
            # which the candidate packing would invalidate.
            return torch.ops.aten.view.dtype(resized.permute(0, 2, 3, 1), torch.int16)

        x = torch.randn(1, 4, 6, 8)
        exported, nodes = self.capture(operation, x)
        expected = operation(x)
        graph = str(exported.graph)
        strides = [node.meta['val'].stride() for node in nodes]
        materialize_value_inputs(exported)
        self.assertEqual(str(exported.graph), graph)
        self.assertEqual(nodes[0].meta['tclmachine_layout_skip_reason'], 'layout_propagation_failed')
        self.assertEqual([node.meta['val'].stride() for node in nodes], strides)
        self.assertTrue(torch.equal(exported.module()(x), expected))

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

    def test_legal_strided_split_view_reuses_reshape_before_dense_boundary(self):
        def operation(x, target):
            split = torch.ops.aten.slice.Tensor(x.transpose(1, 2), 2, 0, 2048)
            return target(split, [1, 16, 16, 128]).transpose(1, 2).contiguous()
        for target in (torch.ops.aten.view.default, torch.ops.aten._unsafe_view.default):
            for dtype in (torch.bfloat16, torch.float32, torch.int32, torch.int64):
                with self.subTest(target=target, dtype=dtype):
                    x = torch.arange(6144 * 16).reshape(1, 6144, 16).to(dtype)
                    ep, nodes = self.capture(lambda x: operation(x, target), x)
                    view = next(n for n in nodes if n.target is target)
                    self.assertFalse(view.args[0].meta['val'].is_contiguous())
                    found = collect_layout(nodes[0])
                    self.assertIs(found['last'], nodes[-1])
                    self.assertEqual(found['consumed'], tuple(nodes))
                    self.assertEqual([s['op'] for s in found['operations']],
                                     ['permute', 'slice', 'reshape', 'permute', 'contiguous'])
                    self.assertEqual(found['output_spec']['shape'], [1, 16, 16, 128])
                    self.assertTrue(torch.equal(ep.module()(x), operation(x, target)))

    def test_strided_view_proof_rejects_inconsistent_metadata_and_element_count(self):
        def operation(x):
            sliced = torch.ops.aten.slice.Tensor(x.transpose(1, 2), 2, 1, 5)
            return sliced.view(2, 4, 2, 2).contiguous()
        x = torch.arange(96).reshape(2, 12, 4)
        _, nodes = self.capture(operation, x)
        view = next(n for n in nodes if n.target is torch.ops.aten.view.default)
        original = view.meta['val']
        bad_values = (torch.empty(original.shape, dtype=original.dtype),
                      original.to(torch.float32),
                      original.as_strided(original.shape, original.stride(), storage_offset=0),
                      torch.empty(2, 4, 4, dtype=original.dtype))
        for value in bad_values:
            with self.subTest(shape=value.shape, stride=value.stride(), dtype=value.dtype,
                              offset=value.storage_offset()):
                view.meta['val'] = value
                self.assertIsNone(collect_layout(nodes[0]))
        view.meta['val'] = original
        view.args = (view.args[0], [2, 4, 2, 3])
        self.assertIsNone(collect_layout(nodes[0]))

    def test_legal_strided_view_still_needs_closed_region_and_dense_source(self):
        def view(x):
            return torch.ops.aten.slice.Tensor(x.transpose(1, 2), 2, 1, 5).view(2, 4, 2, 2)
        x = torch.arange(96).reshape(2, 12, 4)
        _, nodes = self.capture(view, x)
        self.assertIsNone(collect_layout(nodes[0]))
        def fanout(x):
            result = view(x)
            return result, result.contiguous()
        _, nodes = self.capture(fanout, x)
        self.assertIsNone(collect_layout(nodes[0]))
        source = torch.ops.aten.slice.Tensor(x.transpose(1, 2), 2, 1, 5)
        _, nodes = self.capture(lambda x: x.view(2, 4, 2, 2).contiguous(), source)
        self.assertIsNone(collect_layout(nodes[0]))

    def test_layout_metadata_proof_uses_public_strides_offsets_and_static_attributes(self):
        _,nodes=self.capture(lambda x:torch.ops.aten.slice.Tensor(x.transpose(1,2),2,1,5).view(2,4,2,2),
                             torch.empty(2,12,4))
        for node in nodes:self.assertIsNone(layout_boundary_reason(node))
        view=nodes[-1];original=view.meta['val']
        view.meta['val']=torch.empty(original.shape,dtype=original.dtype)
        self.assertEqual(layout_boundary_reason(view),'layout_metadata')
        view.meta['val']=original
        nodes[1].args=(*nodes[1].args,2)
        self.assertEqual(layout_boundary_reason(nodes[1]),'layout_metadata')
        for step in (0,-1):
            nodes[1].args=(*nodes[1].args[:-1],step)
            self.assertEqual(layout_boundary_reason(nodes[1]),'layout_attributes')

    def test_frontier_reports_escape_stride_sensitive_and_mutable_uses(self):
        from tplmachine.graph_capture import _value_consumer_reason
        reason=lambda n:_value_consumer_reason(n,{'aten.add.Tensor'})
        def operation(x):
            y=x.t();return (y[:2]+1).contiguous(),(y[2:]+1).contiguous()
        ep,nodes=self.capture(operation,torch.empty(8,4))
        self.assertIsNone(layout_frontier_reason(nodes[0],reason))
        def escape(x):
            y=x.t();return y[:2],(y[2:]+1).contiguous()
        _,nodes=self.capture(escape,torch.empty(8,4))
        self.assertEqual(layout_frontier_reason(nodes[0],reason),'escaping_output')
        def stride(x):
            y=x.t();return y.as_strided((2,8),(1,4)),(y+1).contiguous()
        _,nodes=self.capture(stride,torch.empty(8,4))
        self.assertEqual(layout_frontier_reason(nodes[0],reason),'stride_sensitive_or_unknown_consumer')
        graph=torch.fx.Graph();x=graph.placeholder('x');mutation=graph.call_function(torch.ops.aten.copy_.default,(x,x))
        self.assertEqual(_value_consumer_reason(mutation,{'aten.copy_.default'}),'mutable_or_unknown_consumer')

    def test_frontier_keeps_a_bounded_layout_graph(self):
        from tplmachine.graph_capture import _value_consumer_reason
        def operation(x):
            y=x.t();return tuple(y.select(0,i)+1 for i in range(65))
        _,nodes=self.capture(operation,torch.empty(4,65))
        reason=lambda n:_value_consumer_reason(n,{'aten.add.Tensor'})
        self.assertEqual(layout_frontier_reason(nodes[0],reason),'layout_frontier_limit')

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
        self.assertIsNone(collect_layout(nodes[-1]))  # Escaping strided output stays rejected.
        _, nodes = self.capture(lambda x: x[:, ::2].contiguous(), torch.randn(4, 8))
        found=collect_layout(nodes[0])
        self.assertIs(found['last'],nodes[-1])
        self.assertEqual(found['output_spec']['shape'],[4,4])
        self.assertIn('gather(',build_layout((4,8),'f32',found['operations']).dsl)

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
