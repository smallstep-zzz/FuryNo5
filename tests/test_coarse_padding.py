import os
import unittest

from tplmachine.coarse_padding import sentinel_patches


def geometry(h=4, w=5, kh=3, kw=3, sh=1, sw=1, ph=1, pw=1, c=2):
    u, v = (h+2*ph-kh)//sh+1, (w+2*pw-kw)//sw+1
    return dict(B=1, C=c, H=h, W=w, KH=kh, KW=kw, SH=sh, SW=sw, PH=ph, PW=pw,
                U=u, V=v, P=u*v, R=kh*kw, F=c*kh*kw, G=u*v*kh*kw)


def indices(d):
    sentinel = d['H']*d['W']
    result = []
    for u in range(d['U']):
        for v in range(d['V']):
            for kh in range(d['KH']):
                for kw in range(d['KW']):
                    y, x = u*d['SH']+kh-d['PH'], v*d['SW']+kw-d['PW']
                    result.append(y*d['W']+x if 0 <= y < d['H'] and 0 <= x < d['W'] else sentinel)
    return result


class CoarsePaddingTests(unittest.TestCase):
    def test_multiplier_one_depthwise_keeps_channel_separate(self):
        source='\n'.join(sentinel_patches(geometry() | {'Groups':2,'K':2}, {}))
        self.assertIn('packed: [C, B, P, R]/f32',source)
        self.assertNotIn('write.to([B, P, C, R]/f32)',source)

    def test_single_zero_operand_and_filter_order(self):
        dims, sizes = geometry(), {}
        source = '\n'.join(sentinel_patches(dims, sizes))
        self.assertEqual(sizes, dict(T=20, Z=21, One=1))
        self.assertEqual(source.count('concat('), 1)
        self.assertIn('concat([pixels, zero_row])', source)
        self.assertIn('grid: [U, V, KH, KW]/i32', source)
        self.assertIn('gather(table, indices, Z)', source)
        self.assertIn('packed: [B, P, C, R]/f32', source)
        self.assertIn('row_offsets_frames: [U]/i32 = arange(start=0, 20, step=5)', source)
        self.assertIn('row_offsets_taps: [KH]/i32 = arange(start=0, 15, step=5)', source)
        self.assertIn('col_offsets_frames: [V]/i32 = arange(start=0, 5, step=1)', source)
        self.assertIn('%3 = ve.exec(%2 -_fxp i6)', source)
        self.assertIn('%1 < i5', source)
        self.assertIn('%1 < i25', source)
        self.assertIn('%1 < i1', source)
        self.assertIn('%1 < i6', source)
        for name in ('row_masked', 'grid'):
            block = source.split(f'    {name}: ', 1)[1].split('\n    )', 1)[0]
            self.assertEqual(block.count('ve.exec(if %1 <'), 2)
            self.assertNotIn('ve.exec(if %0 <', block)
        self.assertIn('%0 = read(row_masked)', source)
        self.assertNotIn('/bf16', source)

    def test_rejects_bad_contract_before_mutating_axes(self):
        for change in ({'B': 2}, {'Groups': 2}, {'Groups': True}, {'PH': -1}, {'SH': 0}, {'C': True},
                       {'U': 9}, {'G': 2}, {'F': 4}):
            sizes = {}
            with self.subTest(change=change), self.assertRaises(ValueError):
                sentinel_patches(dict(geometry(), **change), sizes)
            self.assertEqual(sizes, {})
        with self.assertRaises(ValueError):
            sentinel_patches(geometry(), {}, dtype='bf16')
        with self.assertRaisesRegex(ValueError, 'i32'):
            sentinel_patches(geometry(h=50000, w=50000, kh=1, kw=1, ph=0, pw=0), {})

    def test_corner_and_horizontal_wrap(self):
        dims = geometry(h=2, w=3)
        self.assertEqual(indices(dims)[:9], [6, 6, 6, 6, 0, 1, 6, 3, 4])
        self.assertEqual(indices(dims)[18:27], [6, 6, 6, 1, 2, 6, 4, 5, 6])

    @unittest.skipUnless(os.environ.get('FURY_TEST_TORCH') == '1', 'explicit Torch oracle opt-in')
    def test_torch_patch_oracle(self):
        import torch
        import torch.nn.functional as functional

        torch.set_num_threads(2)
        cases = [geometry(), geometry(h=5, w=8, kh=2, kw=3, sh=2, sw=3, ph=2, pw=1),
                 geometry(h=2, w=3), geometry(h=7, w=4, kh=1, kw=2, ph=0, pw=0)]
        for dims in cases:
            with self.subTest(dims=dims):
                x = torch.arange(dims['C']*dims['H']*dims['W'], dtype=torch.float32).reshape(
                    1, dims['C'], dims['H'], dims['W'])
                table = torch.cat((x.flatten(2).transpose(1, 2), torch.zeros(1, 1, dims['C'])), dim=1)
                actual = table[:, indices(dims)].reshape(1, dims['P'], dims['R'], dims['C']).permute(0, 1, 3, 2)
                expected = functional.unfold(x, (dims['KH'], dims['KW']),
                                             padding=(dims['PH'], dims['PW']),
                                             stride=(dims['SH'], dims['SW'])).transpose(1, 2).reshape_as(actual)
                self.assertTrue(torch.equal(actual, expected))


if __name__ == '__main__':
    unittest.main()
