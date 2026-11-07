import unittest

from tplmachine.io import InputError
from tplmachine.research.rules import SchedulePlan,build,propose


class LinearBiasRoundingTests(unittest.TestCase):
 def fixture(self,dtype):
  import torch
  kind=getattr(torch,dtype)
  args=(torch.full((2,3,1),32.25,dtype=kind),torch.full((5,1),32.25,dtype=kind),torch.full((5,),-1040.,dtype=kind))
  contract={'family':'linear','attributes':{'out_features':5,'bias':True},
            'inputs':[{'shape':list(v.shape),'dtype':dtype} for v in args]}
  return contract,args

 def test_low_precision_separate_bias_violates_fixed_oracle(self):
  import torch
  for dtype in ('bfloat16','float16'):
   with self.subTest(dtype=dtype):
    contract,args=self.fixture(dtype)
    expected=torch.nn.functional.linear(*args)
    rounded=torch.nn.functional.linear(*args[:2])+args[2]
    self.assertEqual(expected.flatten()[0].item(),.0625)
    self.assertEqual(rounded.flatten()[0].item(),0.)
    self.assertFalse(torch.allclose(expected.float(),rounded.float(),atol=.02,rtol=.02))
    plans=propose(contract)
    self.assertFalse(any(p.separate_bias for p in plans))
    for plan in plans:
     actual=build(contract,plan)(*args)
     self.assertEqual(actual.dtype,args[0].dtype)
     torch.testing.assert_close(actual,expected,atol=0,rtol=0)

 def test_explicit_invalid_plan_is_rejected(self):
  for dtype in ('bfloat16','float16'):
   with self.subTest(dtype=dtype):
    contract,_=self.fixture(dtype)
    with self.assertRaisesRegex(InputError,'rounding before bias'):
     build(contract,SchedulePlan(separate_bias=True))

 def test_float32_separate_bias_remains_available(self):
  import torch
  contract,args=self.fixture('float32')
  plans=[p for p in propose(contract) if p.separate_bias]
  self.assertTrue(plans)
  expected=torch.nn.functional.linear(*args)
  for plan in plans:
   torch.testing.assert_close(build(contract,plan)(*args),expected)


if __name__=='__main__':unittest.main()
