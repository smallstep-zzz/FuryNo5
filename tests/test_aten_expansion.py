import unittest
from unittest.mock import patch
import torch
from tplmachine.aten import plan_aten_call,Unsupported
from tplmachine.aten_runtime import register_prepared,_runtime_supported

class Expansion(unittest.TestCase):
 def test_each_new_contract_has_explicit_cpu_reference_only(self):
  t=lambda *s:torch.randn(*s,dtype=torch.bfloat16)
  cases=[('aten.matmul.default',(t(3,7),t(7,5))),('aten.bmm.default',(t(2,3,7),t(2,7,5))),
         ('aten.matmul.default',(t(2,3,7),t(2,7,5))),('aten.linear.default',(t(3,7),t(5,7))),
         ('aten.linear.default',(t(2,3,7),t(5,7))),('aten.linear.default',(t(2,3,7),t(5,7),t(5)))]
  for name,args in cases:
   c=plan_aten_call(name,args);self.assertTrue(_runtime_supported(c))
   op=register_prepared(c,lambda *_:None,device='privateuseone:0',allow_cpu_reference=True)
   actual=op(*args);expected=torch.matmul(*args) if c.kind in ('mm','bmm') else torch.nn.functional.linear(*args)
   self.assertTrue(torch.equal(actual,expected))
 def test_broadcast_and_noncontiguous_still_rejected(self):
  with self.assertRaises(Unsupported):plan_aten_call('aten.matmul.default',(torch.randn(1,3,7,dtype=torch.bfloat16),torch.randn(2,7,5,dtype=torch.bfloat16)))
