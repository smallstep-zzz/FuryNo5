import unittest

import torch

from tplmachine.edf_export import bind_exported
from tplmachine.execution_plan import _node_scope
from tplmachine.graph_capture import capture_for_export
from tplmachine.static_sdpa import lower_static_sdpa
from tplmachine.spatial_convolution import widen_unrouted_bf16_convolutions
from tplmachine.spatial_sampling import lower_large_spatial_resize


class MaskCasts(torch.nn.Module):
    def forward(self, x, mask):
        keep = mask.to('cpu', torch.bool)  # aten.to.device, as Transformers 5 mask builders emit it
        same = torch.ops.aten.to.dtype_layout(keep, dtype=torch.bool, layout=torch.strided, device=torch.device('cpu'))
        return (x * same.to(x.dtype),)


class PaddedAttention(torch.nn.Module):
    def forward(self, q, k, v, mask):
        n = q.shape[2]
        rows = torch.arange(n).unsqueeze(1).unsqueeze(0).unsqueeze(0)
        cols = torch.arange(n).unsqueeze(0).unsqueeze(0).unsqueeze(0)
        keep = (cols <= rows) & mask.to(torch.bool).view(1, 1, 1, n)
        return (torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep) * 2,)  # SDPA itself is not an output ABI


class PlainAttention(torch.nn.Module):
    def forward(self, q, k, v):
        return (torch.nn.functional.scaled_dot_product_attention(q, k, v) * 2,)


class PatchTranspose(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.ConvTranspose2d(16, 8, kernel_size=4, stride=4).bfloat16()

    def forward(self, x):
        return (self.up(x) * 2,)


class WideConv(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(32, 32, 3, padding=1).bfloat16()

    def forward(self, x):
        return (self.conv(x) * 2,)


class Upsample(torch.nn.Module):
    def __init__(self, size, corners):
        super().__init__()
        self.size, self.corners = size, corners

    def forward(self, x):
        y = torch.nn.functional.interpolate(x, size=self.size, mode='bilinear', align_corners=self.corners)
        return (y * 2,)


class ModeSupport(unittest.TestCase):
    def test_bf16_bilinear_resize_is_two_matmuls(self):
        torch.manual_seed(0)
        for size, corners in (((37, 52), True), ((20, 30), False)):
            model, x = Upsample(size, corners), torch.randn(1, 6, 13, 17, dtype=torch.bfloat16)
            ep = capture_for_export(model, (x,))
            changes = lower_large_spatial_resize(ep)
            self.assertEqual([c.get('bf16_matmul') for c in changes], [True])
            targets = [str(n.target) for n in ep.graph.nodes if n.op == 'call_function']
            self.assertEqual(targets.count('aten.matmul.default'), 2)
            # The only remaining resize builds tap matrices from an identity; it reads no input.
            want = model(x)[0].float()
            got = ep.module()(x)[0].float()
            self.assertLess(((got - want).norm() / want.norm()).item(), 1e-2)

    def test_bf16_attention_runs_whole_on_the_dpe(self):
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 2, 40, 16, dtype=torch.bfloat16) for _ in range(3))
        model = PlainAttention()
        ep = capture_for_export(model, (q, k, v))
        lowered = lower_static_sdpa(ep, bind_exported(ep, (q, k, v)))
        self.assertEqual(len(lowered), 1)
        self.assertTrue(lowered[0].get('bf16_dpe'))
        targets = [str(n.target) for n in ep.graph.nodes if n.op == 'call_function']
        self.assertNotIn('aten._to_copy.default', targets)  # no FP32 widening
        self.assertEqual(targets.count('aten.matmul.default'), 2)
        torch.testing.assert_close(ep.module()(q, k, v)[0].float(), model(q, k, v)[0].float(), rtol=2e-2, atol=2e-2)

    def test_patch_transpose_is_one_matmul(self):
        torch.manual_seed(0)
        model, x = PatchTranspose(), torch.randn(1, 16, 5, 7, dtype=torch.bfloat16)
        ep = capture_for_export(model, (x,))
        changes = widen_unrouted_bf16_convolutions(ep)
        self.assertEqual([c.get('matmul') for c in changes], [[8 * 16, 16, 35]])
        targets = [str(n.target) for n in ep.graph.nodes if n.op == 'call_function']
        self.assertNotIn('aten.conv_transpose2d.input', targets)
        self.assertNotIn('aten._to_copy.default', targets)
        torch.testing.assert_close(ep.module()(x)[0].float(), model(x)[0].float(), rtol=2e-2, atol=2e-2)

    def test_oversized_bf16_conv_runs_in_row_strips(self):
        torch.manual_seed(0)
        model, x = WideConv(), torch.randn(1, 32, 300, 300, dtype=torch.bfloat16)
        ep = capture_for_export(model, (x,))
        changes = widen_unrouted_bf16_convolutions(ep)
        self.assertEqual(len(changes), 1)
        self.assertGreater(changes[0]['strips'], 1)
        targets = [str(n.target) for n in ep.graph.nodes if n.op == 'call_function']
        self.assertNotIn('aten._to_copy.default', targets)
        torch.testing.assert_close(ep.module()(x)[0].float(), model(x)[0].float(), rtol=2e-2, atol=5e-2)

    def test_tensor_casts_are_canonical(self):
        x, mask = torch.randn(2, 8), torch.tensor([[1, 0] * 4] * 2, dtype=torch.int32)
        ep = capture_for_export(MaskCasts(), (x, mask))
        targets = {str(n.target) for n in ep.graph.nodes if n.op == 'call_function'}
        self.assertFalse(targets & {'aten.to.device', 'aten.to.dtype_layout'})
        torch.testing.assert_close(ep.module()(x, mask)[0], MaskCasts()(x, mask)[0], rtol=0, atol=0)

    def test_padded_causal_attention_tiles_exactly(self):
        torch.manual_seed(0)
        q, k, v = (torch.randn(1, 4, 16, 8, dtype=torch.bfloat16) for _ in range(3))
        mask = torch.ones(1, 16, dtype=torch.int32); mask[0, 10:] = 0
        model = PaddedAttention()
        ep = capture_for_export(model, (q, k, v, mask))
        lowered = lower_static_sdpa(ep, bind_exported(ep, (q, k, v, mask)), working_set_bytes=16 << 10)  # forces head/query tiles
        self.assertEqual(len(lowered), 1)
        self.assertTrue(lowered[0]['dynamic_padding'] and lowered[0]['causal'])
        self.assertGreater(sum(lowered[0]['tile_counts'].values()), 3)  # really tiled
        torch.testing.assert_close(ep.module()(q, k, v, mask)[0].float(), model(q, k, v, mask)[0].float(),
                                   rtol=2e-2, atol=2e-2)

    def test_node_scope_is_deepest_module_path(self):
        class Inner(torch.nn.Module):
            def forward(self, x):
                return x + 1

        class Outer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Inner(), Inner()])

            def forward(self, x):
                return self.layers[1](x) * 2

        ep = torch.export.export(Outer(), (torch.randn(2),))
        scopes = {_node_scope(n) for n in ep.graph.nodes if n.op == 'call_function'}
        self.assertIn('layers.1', scopes)
        self.assertIn('', scopes)


if __name__ == '__main__':
    unittest.main()
