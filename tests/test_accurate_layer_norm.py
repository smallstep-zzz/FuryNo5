"""Small CPU gates for unregistered LayerNorm precision candidates."""
import unittest

import torch

from tplmachine.accurate_layer_norm import build_accurate_layer_norm, compensated_addcmul, two_product, two_sum
from tplmachine.fp32_compensation import public_precision_primitives as shared_primitives
from tplmachine.fp32_compensation import two_product as shared_two_product, two_sum as shared_two_sum


class AccurateLayerNormCandidates(unittest.TestCase):
    def test_shared_helpers_keep_existing_imports_as_aliases(self):
        from tplmachine.accurate_layer_norm import public_precision_primitives
        self.assertIs(two_sum,shared_two_sum)
        self.assertIs(two_product,shared_two_product)
        self.assertIs(public_precision_primitives,shared_primitives)

    def test_high_low_helpers_retain_normal_finite_roundoff(self):
        left=torch.tensor([1+2**-23,2**24,1.])
        right=torch.tensor([1-2**-23,1.,2**-25])
        for helper,reference in ((two_sum,left.double()+right.double()),
                                 (two_product,left.double()*right.double())):
            high,low=helper(left,right)
            self.assertEqual(high.dtype,torch.float32)
            self.assertEqual(low.dtype,torch.float32)
            self.assertTrue(torch.equal(high.double()+low.double(),reference))
        with self.assertRaises(ValueError):two_sum(left.double(),right)
        with self.assertRaises(ValueError):two_product(left,right.bfloat16())

    def test_direct_candidate_is_bounded_and_exposes_original_output_and_fp32_stats(self):
        program=build_accurate_layer_norm((1,16,384))
        self.assertEqual(program.shape,(1,16,384))
        self.assertEqual(program.stats_shape,(1,16,1))
        self.assertIn('unregistered',program.precision)
        self.assertIn('return y, mean, rstd',program.dsl)
        self.assertIn('p0: [A0, A1, A2]/bf16',program.dsl)
        self.assertIn('write.to([Rows, W]/bf16)',program.dsl)
        for shape in ((384,),(1,17,384),(1,16,385),(1,16,784)):
            with self.assertRaises(ValueError):build_accurate_layer_norm(shape)
        for eps in (0.,-1.,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):build_accurate_layer_norm((1,16,384),eps)

    def test_discriminates_fma_from_separate_roundings(self):
        left = torch.tensor([1+2**-23, 1-2**-12, 257.])
        right = torch.tensor([1-2**-23, 1+2**-12, 1.5])
        addend = torch.tensor([-1., -1., -.125])
        expected = torch.addcmul(addend, left, right)
        self.assertNotEqual(float((left*right+addend)[0]), float(expected[0]))
        self.assertTrue(torch.equal(compensated_addcmul(addend,left,right).view(torch.int32),
                                    expected.view(torch.int32)))

    def test_nonfinite_and_signed_zero_semantics(self):
        left = torch.tensor([0.,float('inf'),-float('inf'),float('nan'),-0.,-0.])
        right = torch.tensor([float('inf'),2.,2.,1.,2.,-2.])
        addend = torch.tensor([1.,-float('inf'),3.,0.,-0.,-0.])
        expected = torch.addcmul(addend,left,right)
        actual = compensated_addcmul(addend,left,right)
        self.assertTrue(torch.equal(torch.isnan(actual),torch.isnan(expected)))
        finite = ~torch.isnan(expected)
        self.assertTrue(torch.equal(actual[finite].view(torch.int32),expected[finite].view(torch.int32)))

    def test_rejects_implicit_precision_or_scaling_changes(self):
        value = torch.ones(3)
        for changes in ({'value':2},):
            with self.assertRaises(ValueError):compensated_addcmul(value,value,value,**changes)
        with self.assertRaises(ValueError):compensated_addcmul(value.bfloat16(),value,value)

    def test_midpoint_plus_tiny_addend_is_not_a_universal_fma(self):
        value=torch.tensor([1+2**-12])
        addend=torch.tensor([2**-80])
        expected=torch.addcmul(addend,value,value)
        actual=compensated_addcmul(addend,value,value)
        self.assertNotEqual(int(actual.view(torch.int32)[0]),int(expected.view(torch.int32)[0]))

    def test_finite_overflow_recovery_requires_more_than_compensation(self):
        maximum=torch.tensor([torch.finfo(torch.float32).max])
        expected=torch.addcmul(-maximum,maximum,torch.tensor([2.]))
        actual=compensated_addcmul(-maximum,maximum,torch.tensor([2.]))
        self.assertTrue(torch.isfinite(expected).all())
        self.assertTrue(torch.isinf(actual).all())


if __name__ == '__main__':
    unittest.main()
