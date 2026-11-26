"""CPU-only boundary tests; fake SDK is not NPU acceptance evidence."""
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

try:
 import torch
except ImportError:
 torch=None

@unittest.skipIf(torch is None,'optional PyTorch')
class DirectRuntimeTests(unittest.TestCase):
 def test_public_entrypoint_forwards_preparation_options(self):
  import tclmachine
  with patch('tplmachine.direct_runtime.prepare_model') as prepare:
   tclmachine.prepare_model_direct('model',(1,),artifact_root='out',defer_device=True,spatial_convolutions=True)
   prepare.assert_called_once_with('model',(1,),artifact_root='out',device='furiosa:0',defer_device=True,spatial_convolutions=True,cast_all_activations=False)
 def test_bf16_uses_sdk_parameter_policy_without_downcasting_fp32_models(self):
  from tplmachine.direct_runtime import prepare_model
  try:import furiosa.torch as ft
  except ImportError:self.skipTest('optional Furiosa SDK')
  for dtype,expected in ((torch.bfloat16,True),(torch.float32,False)):
   model=torch.nn.Linear(4,3,bias=False).to(dtype).eval().requires_grad_(False)
   with tempfile.TemporaryDirectory() as d,patch.object(ft.compiler,'compile',return_value=SimpleNamespace(serialize=lambda:b'fixture')),patch.object(ft.config,'set_cpu_fallback'),patch.object(ft,'set_fusion'),patch.object(ft,'set_mesh_kind'),patch('tplmachine.direct_runtime._sdk_versions',return_value={'sdk':'test'}):
    with prepare_model(model,(torch.ones(16,4,dtype=dtype),),artifact_root=d,device='cpu',defer_device=True) as result:
     self.assertEqual(result.report['compiler_policy']['implicit_type_casting'],expected)
     self.assertFalse(result.report['compiler_policy']['implicit_type_casting_all_activation'])
 def test_retained_export_does_not_reexport_or_change_parameter_policy(self):
  from tplmachine.direct_runtime import prepare_model
  try:import furiosa.torch as ft
  except ImportError:self.skipTest('optional Furiosa SDK')
  for dtype,expected in ((torch.bfloat16,True),(torch.float32,False)):
   model=torch.nn.Linear(4,3,bias=False).to(dtype).eval().requires_grad_(False)
   inputs=(torch.ones(16,4,dtype=dtype),)
   exported=torch.export.export(model,inputs,strict=False)
   with tempfile.TemporaryDirectory() as d,patch.object(torch.export,'export',side_effect=AssertionError('recapture')),patch.object(ft.compiler,'compile',return_value=SimpleNamespace(serialize=lambda:b'fixture')),patch.object(ft.config,'set_cpu_fallback'),patch.object(ft,'set_fusion'),patch.object(ft,'set_mesh_kind'),patch('tplmachine.direct_runtime._sdk_versions',return_value={'sdk':'test'}):
    with prepare_model(exported,inputs,artifact_root=d,defer_device=True) as result:
     self.assertEqual(result.report['compiler_policy']['implicit_type_casting'],expected)

 def test_inference_batch_norm_matches_public_reference(self):
  from tplmachine.public_decompositions import inference_batch_norm
  torch.manual_seed(9)
  x=torch.randn(2,3,4,4);w=torch.randn(3);b=torch.randn(3)
  mean=torch.randn(3);variance=torch.rand(3)+.1
  expected=torch.nn.functional.batch_norm(x,mean,variance,w,b,training=False,eps=1e-5)
  actual,unused1,unused2=inference_batch_norm(x,w,b,mean,variance,.1,1e-5)
  torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
  self.assertEqual(unused1.numel()+unused2.numel(),0)

 def test_retention_changed_inputs_contract_and_close(self):
  from tplmachine.direct_runtime import prepare_model
  try:
   import furiosa.torch as ft
  except ImportError:
   self.skipTest('optional Furiosa SDK')
  class Program:
   def __init__(self,compiled):pass
   def to(self,device):return self
   def __call__(self,*args):return (args[0].clone(),)
  model=torch.nn.Identity();args=(torch.ones(2,4),)
  # Initialize Torch's lazy export imports before patching the compiler boundary.
  torch.export.export(model,args,strict=False).run_decompositions()
  with tempfile.TemporaryDirectory() as d, \
       patch.object(ft,'Runnable',Program), \
       patch.object(ft.compiler,'compile',return_value=SimpleNamespace(serialize=lambda:b'test-runnable')), \
       patch('tplmachine.direct_runtime._restore_runnable',return_value=SimpleNamespace(serialize=lambda:b'test-runnable')), \
       patch.object(ft.config,'set_cpu_fallback'), \
       patch.object(ft,'set_fusion'),patch.object(ft,'set_mesh_kind'), \
       patch('tplmachine.direct_runtime._sdk_versions',return_value={'sdk':'test'}):
   with prepare_model(model,args,artifact_root=d,device='cpu') as prepared:
    self.assertTrue(torch.equal(prepared(args[0])[0],args[0]))
    self.assertTrue(torch.equal(prepared(torch.zeros(2,4))[0],torch.zeros(2,4)))
    with self.assertRaises(ValueError):prepared(torch.ones(3,4))
    path=Path(prepared.report['artifact_path']);self.assertEqual(path.read_bytes(),b'test-runnable')
    self.assertEqual(json.loads((path.parent/'contract.json').read_text())['artifact_owner'],'TCLMachine')
   with self.assertRaises(RuntimeError):prepared(args[0])
   with prepare_model(model,args,artifact_root=d,device='cpu',defer_device=True) as lazy:
    self.assertTrue(lazy.report['retained_artifact_reused']);self.assertFalse(lazy.report['compiler_called'])
    self.assertNotIn('device_load_s',lazy.report)
    self.assertIs(lazy.activate(),lazy);self.assertIs(lazy.activate(),lazy)
    self.assertIn('device_load_s',lazy.report)
    self.assertTrue(torch.equal(lazy(args[0])[0],args[0]))
   path.write_bytes(b'corrupt')
   with self.assertRaisesRegex(RuntimeError,'integrity'):
    prepare_model(model,args,artifact_root=d,device='cpu')
