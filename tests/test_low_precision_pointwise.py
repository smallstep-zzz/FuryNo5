import unittest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from tplmachine.low_precision_pointwise import normalize_frozen_bf16_pointwise


torch.set_num_threads(2)


class LowPrecisionPointwiseTest(unittest.TestCase):
    def check(self, fn, args, changed):
        source = make_fx(fn)(*args)
        before = str(source.graph)
        result, summary = normalize_frozen_bf16_pointwise(source)
        self.assertEqual(str(source.graph), before)
        self.assertEqual(len(summary['rewritten']), changed)
        # Different values on every invocation, including arbitrary BF16 bit patterns.
        for seed in (1, 7):
            torch.manual_seed(seed)
            inputs = [torch.randint(-32768, 32768, a.shape, dtype=torch.int16).view(torch.bfloat16)
                      if a.dtype == torch.bfloat16 else torch.randn_like(a) for a in args]
            # Retain the captured input stride, including transposes and slices.
            for i, a in enumerate(args):
                laid_out = torch.empty_strided(a.shape, a.stride(), dtype=a.dtype)
                laid_out.copy_(inputs[i])
                inputs[i] = laid_out
            with torch.no_grad():
                expected, actual = source(*inputs), result(*inputs)
            self.assertEqual(expected.dtype, actual.dtype)
            self.assertEqual(expected.shape, actual.shape)
            self.assertEqual(expected.stride(), actual.stride())
            self.assertEqual(expected.storage_offset(), actual.storage_offset())
            self.assertTrue(torch.equal(torch.isnan(expected), torch.isnan(actual)))
            mask = ~torch.isnan(expected)
            bit_type = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
            self.assertTrue(torch.equal(expected.view(bit_type)[mask], actual.view(bit_type)[mask]))
            differences = (expected.view(bit_type) != actual.view(bit_type)) & ~mask
            print('NaN payload differences:', int(differences.sum()))
        return source, result

    def test_shapes_rounding_and_broadcast(self):
        for shape in ((64, 1024), (1, 40, 2048), (2048,)):
            x = torch.zeros(shape, dtype=torch.bfloat16)
            self.check(lambda a, b: (a + b) * b + a, (x, x), 3)
        self.check(lambda a, b: a * b, (torch.zeros(2048, dtype=torch.bfloat16),
                   torch.zeros(1, 40, 2048, dtype=torch.bfloat16)), 1)

    def test_layout_and_alias(self):
        for x in (torch.zeros(5, 7, dtype=torch.bfloat16).t(),
                  torch.zeros(10, 14, dtype=torch.bfloat16)[::2, ::2]):
            self.check(lambda a, b: a + b, (x, x), 1)
        x = torch.zeros(8, dtype=torch.bfloat16)
        source = make_fx(lambda a, b: (a, (a + b).view(2, 4)))(x, x)
        result, _ = normalize_frozen_bf16_pointwise(source)
        out = result(x, x)
        self.assertIs(out[0], x)
        self.assertNotEqual(out[1].untyped_storage().data_ptr(), x.untyped_storage().data_ptr())

    def test_special_values_and_halfway(self):
        bits = torch.tensor([0, -32768, 1, -32767, 128, 16256, 16257, 15360,
                             32640, -128, 32705, -63], dtype=torch.int16)
        x = bits.view(torch.bfloat16)
        for op in (torch.ops.aten.add.Tensor, torch.ops.aten.mul.Tensor):
            source = make_fx(lambda a, b: op(a, b))(x, x)
            result, _ = normalize_frozen_bf16_pointwise(source)
            for y in (x, -x, torch.full_like(x, 0.00390625)):
                expected, actual = source(x, y), result(x, y)
                finite = ~torch.isnan(expected)
                self.assertTrue(torch.equal(expected.view(torch.int16)[finite], actual.view(torch.int16)[finite]))
                self.assertTrue(torch.equal(torch.isnan(expected), torch.isnan(actual)))
                print('Special NaN payload differences:', int(((expected.view(torch.int16) != actual.view(torch.int16)) & ~finite).sum()))

    def test_unchanged_neighbors(self):
        x = torch.zeros(4, dtype=torch.bfloat16)
        self.check(lambda a, b: a + b, (x, x.float()), 0)
        self.check(lambda a, b: torch.add(a, b, alpha=2), (x, x), 0)
        self.check(lambda a, b: a + 2, (x, x), 0)

    def test_opt_in_scalar_exhaustive(self):
        from tplmachine.low_precision_pointwise import _scalar_candidate
        values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        for scalar in (0.125, 0.08838834764831845, 2, -0.0, 0.0):
            source = make_fx(lambda a: torch.ops.aten.mul.Tensor(a, scalar))(values)
            unchanged, default = normalize_frozen_bf16_pointwise(source)
            self.assertEqual(len(default['rewritten']), 0)
            result, summary = normalize_frozen_bf16_pointwise(source, include_scalars=True)
            self.assertEqual(len(summary['rewritten']), 1)
            expected, actual = source(values), result(values)
            mask = ~torch.isnan(expected)
            self.assertTrue(torch.equal(torch.isnan(expected), torch.isnan(actual)))
            self.assertTrue(torch.equal(expected.view(torch.int16)[mask], actual.view(torch.int16)[mask]))
            self.assertEqual(summary['rewritten'][0]['exhaustive_bf16_patterns'], 65536)
            print('Scalar exhaustive proof:', scalar, _scalar_candidate(scalar))
        x = torch.zeros(8, dtype=torch.bfloat16)
        for scalar in (True, float('inf'), float('nan')):
            source = make_fx(lambda a: torch.ops.aten.mul.Tensor(a, scalar))(x)
            _, summary = normalize_frozen_bf16_pointwise(source, include_scalars=True)
            self.assertFalse(summary['rewritten'])

    def test_rejections_and_shared_state(self):
        x = torch.zeros(4, dtype=torch.bfloat16)
        for source in (make_fx(lambda a: a.add_(1))(x.clone()),
                       make_fx(lambda a: a + a)(x.clone().requires_grad_())):
            with self.assertRaises(ValueError):
                normalize_frozen_bf16_pointwise(source)
        module = torch.nn.Module()
        module.register_buffer('weight', x)
        graph = torch.fx.Graph()
        a = graph.placeholder('a'); a.meta['val'] = x
        b = graph.get_attr('weight'); b.meta['val'] = x
        c = graph.call_function(torch.ops.aten.add.Tensor, (a, b)); c.meta['val'] = x.clone()
        graph.output(c)
        source = torch.fx.GraphModule(module, graph)
        result, summary = normalize_frozen_bf16_pointwise(source)
        self.assertIs(result.weight, source.weight)
        self.assertEqual(len(summary['rewritten']), 1)


if __name__ == '__main__':
    unittest.main()
