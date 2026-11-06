import unittest,types
from unittest.mock import patch
from tplmachine.research.expanded_models import inspect_model

class MetadataAdmissionTests(unittest.TestCase):
 def info(self,size=1000,total=100,license='apache-2.0'):
  return types.SimpleNamespace(gated=False,private=False,card_data={'license':license},siblings=[types.SimpleNamespace(rfilename='model.safetensors',size=size)],sha='a'*40,safetensors=types.SimpleNamespace(total=total),config={'model_type':'bert'})
 def test_no_weight_download_and_bounded_admission(self):
  import sys
  module=types.SimpleNamespace(HfApi=lambda:types.SimpleNamespace(model_info=lambda *a,**k:self.info()))
  with patch.dict(sys.modules,{'huggingface_hub':module}):
   item=inspect_model(('encoder','text','example/small'))
   self.assertEqual(item['revision'],'a'*40);self.assertEqual(item['fixture_limit'],24);self.assertEqual(item['admission'],'allowed')
 def test_rejects_large_unknown_or_unreviewed_metadata(self):
  import sys
  from tplmachine.io import InputError
  for info in (self.info(size=0),self.info(size=1_500_000_001),self.info(total=20_000_000_001),self.info(license='other')):
   module=types.SimpleNamespace(HfApi=lambda:types.SimpleNamespace(model_info=lambda *a,**k:info))
   with patch.dict(sys.modules,{'huggingface_hub':module}),self.assertRaises(InputError):inspect_model(('encoder','text','example/model'))

class FunctionalGateTests(unittest.TestCase):
 def test_unstable_timing_can_prove_function_but_not_bad_numerics(self):
  import tempfile
  from pathlib import Path
  from tplmachine.io import write_json
  from tplmachine.research.expanded_handoff import functional_coverage
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.research.expanded_handoff.proof_intact',return_value=True):
   p=Path(d)/'runs/q/prepared/c';p.mkdir(parents=True)
   write_json(p/'prepare.json',{'workload':{'contract':{'family':'conv_bn_relu','inputs':[{'dtype':'bfloat16'}]}}})
   record=dict(status='unstable',source='hardware',expected_environment={'sdk':'test'},observed_environment={'sdk':'test'},numerical_passed=True,completion_confirmed=True,npu_tasks=40,cpu_routes=0,unknown_graphs=0,compiler_calls=0)
   write_json(p/'measurement.json',record);self.assertEqual(functional_coverage([d]),{('conv_bn_relu','bfloat16')})
   record['numerical_passed']=False;write_json(p/'measurement.json',record);self.assertFalse(functional_coverage([d]))
