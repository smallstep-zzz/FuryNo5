"""CPU evidence for the JEV projection and SAM activation boundary."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tplmachine.fp32_contraction import build_fp32_contraction
from tplmachine.graph_capture import capture_for_export


def jev_fixture():
    import torch

    class Projection(torch.nn.Module):
        def forward(self, x, weight, base):
            delta = torch.mm(x, weight.t()) * 2.0
            return delta, (base.float() + delta).bfloat16()

    rng = torch.Generator().manual_seed(31)
    # Dyadic operands keep the contraction exact even with different reduction orders.
    x = torch.randint(-8, 9, (34, 16), generator=rng).float() / 16
    weight = torch.randint(-8, 9, (4096, 16), generator=rng).float() / 32
    base = torch.randint(-8, 9, (34, 4096), generator=rng).bfloat16() / 8
    # The first residual is just above a BF16 midpoint. Rounding delta early loses it.
    x[0].zero_()
    x[0, :2] = 1.0
    weight[0].zero_()
    weight[0, 0] = 2**-9
    weight[0, 1] = 2**-19
    base[0, 0] = 1.0
    return Projection().eval(), (x, weight, base)


def spec(value):
    return {'shape': tuple(value.shape), 'stride': value.stride(),
            'dtype': str(value.dtype).removeprefix('torch.')}


@unittest.skipUnless(find_spec('torch'), 'requires PyTorch')
class ProjectionTests(unittest.TestCase):
    def test_jev_capture_preserves_projection_and_residual_rounding(self):
        import torch

        model, inputs = jev_fixture()
        exported = capture_for_export(model, inputs)
        product = next(n for n in exported.graph.nodes if n.target == torch.ops.aten.mm.default)
        x, packed = (n.meta['val'] for n in product.args)
        program = build_fp32_contraction([spec(x), spec(packed)])
        self.assertEqual((program.shape, program.dtype, program.strategy),
                         ((34, 4096), 'float32', 'materialized'))
        self.assertEqual(packed.stride(), (4096, 1))

        for x, weight, base in (inputs, (-inputs[0], inputs[1], inputs[2])):
            delta, result = exported.module()(x, weight, base)
            expected_delta, expected_result = model(x, weight, base)
            self.assertEqual((delta.shape, delta.dtype), ((34, 4096), torch.float32))
            self.assertEqual((result.shape, result.dtype), ((34, 4096), torch.bfloat16))
            self.assertTrue(torch.equal(delta.view(torch.int32), expected_delta.view(torch.int32)))
            self.assertTrue(torch.equal(result.view(torch.int16), expected_result.view(torch.int16)))
        delta, result = model(*inputs)
        self.assertEqual(result[0, 0].item(), 1.0 + 2**-7)
        self.assertEqual((inputs[2] + delta.bfloat16())[0, 0].item(), 1.0)

    def test_jev_rejects_unpacked_rhs_and_mismatched_inner_axis(self):
        _, (x, weight, _) = jev_fixture()
        with self.assertRaisesRegex(ValueError, 'dense'):
            build_fp32_contraction([spec(x), spec(weight.t())])
        with self.assertRaisesRegex(ValueError, 'matching K'):
            build_fp32_contraction([spec(x), spec(weight[:, :15].t().contiguous())])

    @unittest.skipUnless(find_spec('fxbx') and find_spec('fxbex'), 'requires FXB consumer')
    def test_jev_plan_preflight_admits_both_stages(self):
        from tplmachine.execution_plan import export_model

        model, inputs = jev_fixture()
        with TemporaryDirectory() as tmp:
            report = export_model(model, inputs, Path(tmp) / 'projection.fxb', preflight_only=True)
        self.assertEqual(report['status'], 'admitted_not_compiled')
        # 34x16x4096 exceeds the 2**20-element materialized FP32 bound, so the contraction is
        # planned as 32-row tiles (32 + 2 padded to 32) and restored: 13 regions instead of 6.
        contraction, = report['materialized_fp32_contractions']
        self.assertEqual(contraction['row_tiles'], [32, 2])
        self.assertEqual(report['regions'], 13)

    def test_bf16_addmm_activation_rounds_affine_before_gelu(self):
        import torch
        from torch.nn.functional import gelu

        x = torch.tensor([[1., 2**-8], [1., 2**-8]], dtype=torch.bfloat16)
        weight = torch.ones((2, 2), dtype=torch.bfloat16)
        bias = torch.tensor([-1., 0.], dtype=torch.bfloat16)
        expected = torch.ops.aten._addmm_activation.default(bias, x, weight, use_gelu=True)
        affine = torch.mm(x.float(), weight.float()) + bias.float()
        explicit = gelu(affine.bfloat16())
        self.assertTrue(torch.equal(explicit, expected))
        early = gelu(torch.mm(x, weight) + bias)
        late = gelu(affine).bfloat16()
        self.assertEqual(early[0, 0].item(), 0.0)
        self.assertEqual(late[0, 1].item(), 0.84375)
        self.assertEqual(expected[0, 1].item(), 0.83984375)


if __name__ == '__main__':
    unittest.main()
