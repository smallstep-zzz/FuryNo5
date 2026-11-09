import unittest
import torch
from tplmachine.region_families import build,contract
from tplmachine.research.region_race import fixture
from tplmachine.research.l2_rules import compare
from tplmachine.io import InputError
class Families(unittest.TestCase):
 def test_public_variants_match_independent_rounding_oracle(self):
  for family,shape in [('residual_layer_norm',[3,16,16]),('residual_gated_mlp',[3,16,32]),('attention_qkv',[2,8,16])]:
   args,ref=fixture(family,shape)
   for variant in ('official','decomposed') if family!='residual_gated_mlp' else ('official',):
    model,c=build(family,variant,args);self.assertTrue(compare(model(*args),ref,{'atol':.02,'rtol':.02})['passed'])
 def test_mask_state_and_bad_contract_are_not_implicitly_admitted(self):
  args,_=fixture('attention_qkv',[2,8,16])
  with self.assertRaises(InputError):contract('attention_qkv',(*args,torch.ones(8,8,dtype=torch.bfloat16)))
  with self.assertRaises(InputError):contract('stateful_attention',args)
 def test_epsilon_is_fixed_positive(self):
  args,_=fixture('residual_layer_norm',[3,16,16])
  with self.assertRaises(InputError):contract('residual_layer_norm',args,eps=-1)
 def test_attention_scratch_not_just_input_size_is_bounded(self):
  args=(torch.empty(1,6000,16,dtype=torch.bfloat16),torch.empty(1,16,6000,dtype=torch.bfloat16),torch.empty(1,6000,16,dtype=torch.bfloat16))
  with self.assertRaises(InputError):contract('attention_qkv',args)
 def test_residual_widening_preserves_bf16_add(self):
  from tplmachine.region_families import residual_sum
  x=torch.tensor([32.25,1e-20,-16.,.5],dtype=torch.bfloat16);r=torch.tensor([-32.,1e-20,16.,1e-4],dtype=torch.bfloat16)
  self.assertTrue(torch.equal(residual_sum(x,r),x+r))
 def test_equal_infinities_cannot_pass_the_shared_oracle_gate(self):
  v=torch.tensor([float('inf')]);self.assertFalse(compare(v,v,{'atol':.02,'rtol':.02})['passed'])
 def test_fixture_admission_precedes_any_tensor_allocation(self):
  from unittest.mock import patch
  with patch('torch.randn',side_effect=AssertionError('allocation before admission')):
   with self.assertRaises(InputError):fixture('attention_qkv',[16,8192,8192])
