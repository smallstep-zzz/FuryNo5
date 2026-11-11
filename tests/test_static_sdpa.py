import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional Torch')
class StaticAttention(unittest.TestCase):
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
