"""Admission boundaries for reusable attention and guarded static preparation."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
try:
 import torch
except ImportError:
 torch=None

@unittest.skipIf(torch is None,'optional PyTorch')
class SemanticIntegration(unittest.TestCase):
 def export(self,model,inputs,path,**kwargs):
  try:import fxbx
  except ImportError:self.skipTest('matching fxbX consumer required')
  from tplmachine.execution_plan import export_model
  with patch('tplmachine.execution_plan._compile_groups') as compiler:
   value=export_model(model.eval().requires_grad_(False),inputs,path,preflight_only=True,**kwargs)
   compiler.assert_not_called()
  return value
 def test_high_rank_attention_admitted_without_compiling_or_loading(self):
  class Attention(torch.nn.Module):
   def forward(self,q,k,v):return torch.matmul(torch.softmax(torch.matmul(q,k),-1),v)
  args=tuple(torch.ones(s,dtype=torch.bfloat16) for s in ((1,2,4,8),(1,2,8,4),(1,2,4,8)))
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'attention.fxb';r=self.export(Attention(),args,path)
   self.assertEqual(r['status'],'admitted_not_compiled');self.assertFalse(path.exists())
   inv=json.loads((Path(str(path)+'.plan')/'operator-inventory.json').read_text())
   self.assertTrue(all(n['admission']=='metadata_admitted' and n['npu_execution']=='unknown' for n in inv['nodes']))
 def test_static_embedding_indices_require_hash_guard_capability(self):
  try:from fxbex.execution_fxb import ExecutionFXB
  except ImportError:self.skipTest('matching fxbX consumer required')
  class Lookup(torch.nn.Module):
   def __init__(self):
    super().__init__();self.weight=torch.nn.Parameter(torch.ones(32,8,dtype=torch.bfloat16),requires_grad=False)
    self.register_buffer('positions',torch.arange(32).view(1,32),persistent=False)
   def forward(self,x):return torch.nn.functional.embedding(self.positions[:,:x.shape[1]],self.weight)
  args=(torch.ones(1,8,dtype=torch.int32),)
  with tempfile.TemporaryDirectory() as d,patch.object(ExecutionFXB,'supports_frozen_buffer_guards',True,create=True),patch.object(ExecutionFXB,'supports_zero_input_kernels',True,create=True):
   r=self.export(Lookup(),args,Path(d)/'yes.fxb')
   self.assertEqual(r['static_preparation']['frozen_buffer_guards'],1)
   self.assertGreater(r['static_preparation']['constants'],0)
  with tempfile.TemporaryDirectory() as d,patch.object(ExecutionFXB,'supports_frozen_buffer_guards',False,create=True),patch.object(ExecutionFXB,'supports_zero_input_kernels',True,create=True):
   from tplmachine.edf_export import EDFExportError
   with self.assertRaises(EDFExportError):self.export(Lookup(),args,Path(d)/'no.fxb')
   report=json.loads((Path(d)/'no.fxb.plan/preflight.json').read_text())
   self.assertFalse(report['consumer_capabilities']['supports_frozen_buffer_guards'])
   self.assertGreater(report['static_preparation']['consumer_capability_deferrals']['supports_frozen_buffer_guards'],0)
 def test_static_embedding_range_is_checked_before_compilation(self):
  try:from fxbex.execution_fxb import ExecutionFXB
  except ImportError:self.skipTest('matching fxbX consumer required')
  class Bad(torch.nn.Module):
   def __init__(self):
    super().__init__();self.weight=torch.nn.Parameter(torch.ones(4,8,dtype=torch.bfloat16),requires_grad=False)
    self.register_buffer('positions',torch.arange(32).view(1,32),persistent=False)
   def forward(self,x):return torch.nn.functional.embedding(self.positions[:,:x.shape[1]],self.weight)
  from tplmachine.edf_export import EDFExportError
  with tempfile.TemporaryDirectory() as d,patch.object(ExecutionFXB,'supports_frozen_buffer_guards',True,create=True),patch.object(ExecutionFXB,'supports_zero_input_kernels',True,create=True):
   with self.assertRaisesRegex(EDFExportError,'prepared embedding indices outside'):self.export(Bad(),(torch.ones(1,8,dtype=torch.int32),),Path(d)/'bad.fxb')
 def test_static_advanced_lookup_does_not_silently_wrap_negative_ids(self):
  class Lookup(torch.nn.Module):
   def __init__(self):
    super().__init__();self.weight=torch.nn.Parameter(torch.ones(4,8,dtype=torch.bfloat16),requires_grad=False)
   def forward(self,x):return self.weight[torch.arange(1)-1]+x
  from tplmachine.edf_export import EDFExportError
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaisesRegex(EDFExportError,'prepared embedding indices outside'):
    self.export(Lookup(),(torch.ones(1,8,dtype=torch.bfloat16),),Path(d)/'bad.fxb')
