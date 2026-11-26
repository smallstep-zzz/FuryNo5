import os
import unittest

from tplmachine.pooling_rules import build_coarse_fp32_pool, validate_max_pool2d
from tplmachine.tcl_layout import _strides


def spec(shape=(1, 128, 20, 20), dtype='float32'):
    return dict(shape=list(shape), stride=list(_strides(shape)), dtype=dtype)


class CoarsePoolingTests(unittest.TestCase):
    def test_sentinel_mask_precedes_max_and_keeps_channel_axis(self):
        program = build_coarse_fp32_pool([spec()], dict(kernel_size=5, stride=1, padding=2))
        self.assertEqual(program.shape, (1, 128, 20, 20))
        self.assertEqual(program.dtype, 'float32')
        source = program.dsl
        self.assertIn('packed: [C, B, P, R]/f32', source)
        self.assertIn('indices_by_patch: [P, R]/i32 = reshape(indices)', source)
        self.assertIn('if %1 < i400 { %0 } else { f-inf }', source)
        self.assertIn('%0 = read(padded)\n        %1 = ve.exec(max_f t[R] %0)', source)
        self.assertLess(source.index('padded: '), source.index('reduced: '))
        self.assertIn('spatial: [C, B, U, V]/f32 = reshape(reduced)', source)
        self.assertEqual(source.count('concat('), 1)
        self.assertNotIn('/bf16', source)
        self.assertNotIn('weights:', source)

    def test_other_qualified_geometry_and_existing_bf16_admission(self):
        attrs = dict(kernel_size=3, stride=2, padding=1)
        self.assertEqual(build_coarse_fp32_pool([spec((1, 2, 7, 9))], attrs).shape, (1, 2, 4, 5))
        self.assertEqual(validate_max_pool2d([spec((1, 2, 7, 9), 'bfloat16')], attrs), (1, 2, 4, 5))
        with self.assertRaisesRegex(ValueError, 'BF16'):
            validate_max_pool2d([spec()], attrs)

    def test_rejects_contracts_and_logical_budget(self):
        attrs = dict(kernel_size=5, stride=1, padding=2)
        bad = [spec(dtype='bfloat16'), spec((2, 128, 20, 20)), spec((1, 1, 20, 20)),
               dict(spec(), requires_grad=True), dict(spec(), stride=[1, 2, 3, 4]),
               dict(spec(), shape=[1, True, 20, 20])]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ValueError):
                build_coarse_fp32_pool([value], attrs)
        for change in (dict(ceil_mode=True), dict(dilation=2), dict(stride=2)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                build_coarse_fp32_pool([spec()], attrs | change)
        with self.assertRaisesRegex(ValueError, '512 MiB'):
            build_coarse_fp32_pool([spec((1, 128, 128, 128))], attrs)

    @unittest.skipUnless(os.environ.get('FURY_TEST_TORCH') == '1', 'explicit Torch oracle opt-in')
    def test_torch_sentinel_max_oracle_random_and_all_negative(self):
        import torch
        import torch.nn.functional as functional

        torch.set_num_threads(2)
        generator = torch.Generator().manual_seed(726)
        for kernel, stride, padding in ((3, 2, 1), (5, 1, 2)):
            attrs = dict(kernel_size=kernel, stride=stride, padding=padding)
            for negative in (False, True):
                with self.subTest(kernel=kernel, negative=negative):
                    x = torch.randn((1, 2, 7, 9), generator=generator)
                    if negative:
                        x = -x.abs()-1
                    program = build_coarse_fp32_pool([spec(x.shape)], attrs)
                    _, c, h, w = x.shape
                    _, _, u, v = program.shape
                    indices = []
                    for oy in range(u):
                        for ox in range(v):
                            for ky in range(kernel):
                                for kx in range(kernel):
                                    y, col = oy*stride+ky-padding, ox*stride+kx-padding
                                    indices.append(y*w+col if 0 <= y < h and 0 <= col < w else h*w)
                    index = torch.tensor(indices).reshape(u*v, kernel*kernel)
                    table = torch.cat([x.flatten(2).transpose(1, 2), torch.zeros(1, 1, c)], dim=1)
                    packed = table[:, indices].reshape(1, u*v, kernel*kernel, c).permute(3, 0, 1, 2)
                    padded = torch.where(index[None, None] < h*w, packed, float('-inf'))
                    actual = padded.max(dim=-1).values.reshape(c, 1, u, v).permute(1, 0, 2, 3)
                    expected = functional.max_pool2d(x, kernel, stride, padding)
                    self.assertTrue(torch.equal(actual, expected))


if __name__ == '__main__':
    unittest.main()
