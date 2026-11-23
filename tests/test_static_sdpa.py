import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional Torch')
class StaticAttention(unittest.TestCase):
    def test_query_tiles_preserve_fp32_attention_and_short_tail(self):
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.static_sdpa import lower_static_sdpa

        class Attention(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v).clone()

        generator=torch.Generator().manual_seed(29)
        args=tuple(torch.randn(1,2,n,16,generator=generator) for n in (65,48,48))
        model=Attention()
        captured=capture_for_export(model,args)
        changes=lower_static_sdpa(captured,bind_exported(captured,args),working_set_bytes=256 << 10)
        self.assertEqual(len(changes),1)
        self.assertGreater(changes[0]['tile_counts']['queries'],1)
        torch.testing.assert_close(captured.module()(*args),model(*args),atol=2e-6,rtol=3e-5)

    def test_wide_key_scores_use_column_panels_within_the_compiler_limit(self):
        from unittest.mock import patch
        from tplmachine import static_sdpa
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export

        class Attention(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v).clone()

        generator=torch.Generator().manual_seed(31)
        args=tuple(torch.randn(1,2,n,16,generator=generator) for n in (40,300,300))
        model=Attention()
        captured=capture_for_export(model,args)
        with patch.object(static_sdpa,'FP32_MAX_COLUMNS',128):
            changes=static_sdpa.lower_static_sdpa(captured,bind_exported(captured,args),working_set_bytes=256 << 10)
        self.assertEqual(len(changes),1)
        widths=[n.meta['val'].shape[-1] for n in captured.graph.nodes if n.target==torch.ops.aten.matmul.default]
        self.assertTrue(widths)
        self.assertLessEqual(max(widths),128)
        torch.testing.assert_close(captured.module()(*args),model(*args),atol=2e-6,rtol=3e-5)

    def test_long_bf16_attention_uses_exact_dpe_tiles(self):
        from unittest.mock import patch
        from tplmachine import static_sdpa
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export

        class Attention(torch.nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v).clone()

        generator=torch.Generator().manual_seed(37)
        args=tuple(torch.randn(1,4,64,16,generator=generator).bfloat16() for _ in range(3))
        model=Attention()
        captured=capture_for_export(model,args)
        # Pretend whole tiles above 2 heads x 16 queries do not fit the DPE.
        fits=lambda b,h,q,k,d,f: h<=2 and q<=16
        with patch.object(static_sdpa,'_bf16_attention_fits',fits):
            changes=static_sdpa.lower_static_sdpa(captured,bind_exported(captured,args))
        self.assertEqual(changes[0].get('bf16_tiles'),[1,16])  # heads shrink first
        torch.testing.assert_close(captured.module()(*args).float(),model(*args).float(),atol=2e-2,rtol=2e-2)

    def test_all_true_static_mask_preserves_values_and_strides(self):
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.static_sdpa import lower_static_sdpa

        class Attention(torch.nn.Module):
            def forward(self, value):
                query = value.transpose(1, 2)
                ids = torch.arange(value.shape[1])
                mask = (ids >= 0)[None, None, :, None].expand(1, 1, ids.numel(), ids.numel())
                output = torch.nn.functional.scaled_dot_product_attention(query, query, query, mask)
                return output.transpose(1, 2).reshape(value.shape[0], value.shape[1], -1)

        args = (torch.randn(1, 7, 2, 8, dtype=torch.bfloat16),)
        model = Attention()
        captured = capture_for_export(model, args)
        expected = model(*args)
        changes = lower_static_sdpa(captured, bind_exported(captured, args))
        actual = captured.module()(*args)
        self.assertEqual(len(changes), 1)
        self.assertEqual(actual.stride(), expected.stride())
        torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.008)

    def test_input_mask_is_never_specialized_by_example_values(self):
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.static_sdpa import lower_static_sdpa

        class Attention(torch.nn.Module):
            def forward(self, value, mask):
                output = torch.nn.functional.scaled_dot_product_attention(value, value, value, mask)
                return output + output

        args = (torch.randn(1, 2, 7, 8), torch.ones(7, 7, dtype=torch.bool))
        captured = capture_for_export(Attention(), args)
        self.assertEqual(lower_static_sdpa(captured, bind_exported(captured, args)), [])

    def test_additive_head_mask_accepts_equivalent_singleton_batch_stride(self):
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.static_sdpa import lower_static_sdpa

        class Attention(torch.nn.Module):
            def forward(self, query, bias):
                q = query.squeeze(0).transpose(0, 1).unsqueeze(0)
                k = q.contiguous()
                return torch.nn.functional.scaled_dot_product_attention(q, k, k, bias).transpose(1, 2)

        args = (torch.randn(1, 8, 2, 16), torch.zeros(1, 2, 1, 8))
        model = Attention()
        ep = capture_for_export(model, args)
        changes = lower_static_sdpa(ep, bind_exported(ep, args))
        self.assertEqual(len(changes), 1)
        self.assertTrue(changes[0]['additive_bias'])
        masked = args[1].clone()
        masked[..., ::2] = -float('inf')
        torch.testing.assert_close(ep.module()(args[0], masked), model(args[0], masked), atol=2e-6, rtol=3e-5)

    def test_shared_numeric_padding_is_dynamic_and_all_masked_rows_are_zero(self):
        from tplmachine.attention_mask import build_attention_mask, collect_attention_masks
        from tplmachine.edf_export import bind_exported
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.static_sdpa import lower_static_sdpa

        class Attention(torch.nn.Module):
            def forward(self, value, padding):
                q = value.transpose(1, 2)
                ids = torch.arange(value.shape[1])
                i, j = ids.view(1, 1, -1, 1), ids.view(1, 1, 1, -1)
                keep = padding.to(torch.bool)[torch.arange(value.shape[0]).view(-1, 1, 1, 1), j]
                mask = (keep & (i - j).abs().le(3)).expand(-1, 1, value.shape[1], -1)
                first = torch.nn.functional.scaled_dot_product_attention(q, q, q, mask)
                second = torch.nn.functional.scaled_dot_product_attention(q, q, q, mask)
                return (first + second).transpose(1, 2).contiguous()

        x = torch.randn(2, 7, 2, 8, generator=torch.Generator().manual_seed(26))
        padding = torch.ones(2, 7, dtype=torch.int32)
        args = (x, padding)
        model = Attention()
        captured = capture_for_export(model, args)
        changes = lower_static_sdpa(captured, bind_exported(captured, args))
        self.assertEqual(len(changes), 2)
        self.assertTrue(all(change['dynamic_padding'] for change in changes))
        matmuls = [n for n in captured.graph.nodes if n.target == torch.ops.aten.matmul.default]
        self.assertTrue(matmuls)
        self.assertTrue(all(tuple(n.meta['val'].shape[-2:]) == (8, 8) for n in matmuls))
        records, _ = collect_attention_masks(captured.graph)
        self.assertEqual(len(records), 1)
        record = next(iter(records.values()))
        self.assertEqual(record['attributes']['masked_value'], '-inf')
        self.assertEqual(record['attributes']['window_radius'], 3)
        source = build_attention_mask(record['specs'], record['attributes'])
        self.assertIn('f-inf', source)
        self.assertIn('local: [Q, K]/i32', source)
        for mask in (padding, padding * 0, padding * -1, padding.roll(1).masked_fill(x[:, :, 0, 0] < 0, 0)):
            got = captured.module()(x, mask)
            torch.testing.assert_close(got, model(x, mask), atol=2e-6, rtol=3e-5)
            if not mask.any():
                self.assertTrue(got.eq(0).all())

    def test_static_causal_mask_preserves_values_and_is_admitted(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from tplmachine.edf_export import bind_exported
        from tplmachine.execution_plan import export_model
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.static_sdpa import lower_static_sdpa

        class Attention(torch.nn.Module):
            def forward(self, query, key, value):
                q, k, v = (x.transpose(1, 2) for x in (query, key, value))
                positions = torch.arange(query.shape[1])
                mask = (positions[None, None, None, :] <= positions[None, None, :, None])
                mask = mask.expand(1, 1, query.shape[1], key.shape[1])
                first = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)
                second = torch.nn.functional.scaled_dot_product_attention(k, q, v, mask)
                return tuple(result.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)
                             for result in (first, second))

        generator = torch.Generator().manual_seed(34)
        args = tuple(torch.randn(1, 7, 2, 8, dtype=torch.bfloat16, generator=generator)
                     for _ in range(3))
        model = Attention()
        captured = capture_for_export(model, args)
        changes = lower_static_sdpa(captured, bind_exported(captured, args))
        self.assertEqual(len(changes), 2)
        self.assertTrue(all(change['causal'] for change in changes))
        torch.testing.assert_close(captured.module()(*args), model(*args), atol=.004, rtol=.008)
        with TemporaryDirectory() as directory:
            target = Path(directory) / 'attention.fxb'
            result = export_model(model, args, target, preflight_only=True)
            self.assertEqual(result['static_preparation']['causal_biases'], 1)
            self.assertEqual(result['status'], 'admitted_not_compiled')
            self.assertFalse(target.exists())
