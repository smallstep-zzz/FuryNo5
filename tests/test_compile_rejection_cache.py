"""Exact-contract compile failures are reusable; environment failures are not."""
import tempfile,unittest
from pathlib import Path
from hashlib import sha256
try:
 import torch  # Load SDK entry points before mocking package-version queries.
except ImportError:
 torch=None
from unittest.mock import patch
from tplmachine.execution_plan import _compile_kernel
from tplmachine.edf_export import EDFExportError
def rejection():
 error=EDFExportError('TCL_COMPILE_FAILED','reproduced lowering rejection')
 error.deterministic=True
 return error

@unittest.skipIf(torch is None,'optional PyTorch')
class CompileRejectionCache(unittest.TestCase):
 def test_incomplete_index_and_removed_artifact_can_be_rebuilt(self):
  with tempfile.TemporaryDirectory() as d,patch('importlib.metadata.version',return_value='test'),patch('subprocess.check_output',return_value='test compiler'):
   edf=Path(d)/'model.edf'
   def build(*args,**kwargs):
    edf.write_bytes(b'fixture')
    return dict(edf_path=str(edf),edf_sha256=sha256(b'fixture').hexdigest(),inputs=[],abi={},
                expected_num_fusion=8,compatibility={},compiler_identity={})
   with patch('tplmachine.pointwise_rules.compile_pointwise',side_effect=build) as compiler:
    request=('pointwise',[{'shape':[8],'stride':[1],'dtype':'float32'}],d,{'operation':'neg'})
    _compile_kernel(request)
    self.assertTrue(_compile_kernel(request)['compile_reused'])
    self.assertEqual(compiler.call_count,1)
    receipt=next((Path(d)/'kernel-index').glob('*.json'))
    receipt.write_text('{incomplete')
    _compile_kernel(request)
    edf.unlink()
    _compile_kernel(request)
    self.assertEqual(compiler.call_count,3)
    self.assertEqual(len(list(receipt.parent.glob('*.incomplete-*.json'))),2)
    edf.write_bytes(b'changed')
    with self.assertRaisesRegex(ValueError,'checksum'):_compile_kernel(request)
    self.assertEqual(compiler.call_count,3)

 def test_legacy_linear_rejection_is_cached_too(self):
  with tempfile.TemporaryDirectory() as d,patch('importlib.metadata.version',return_value='test'),patch('subprocess.check_output',return_value='test compiler'),patch('torch.export.export',return_value=object()),patch('tplmachine.edf_export.export_edf',side_effect=rejection()) as compiler:
   x={'shape':[2,8],'stride':[8,1],'dtype':'bfloat16'};w={'shape':[12,8],'stride':[8,1],'dtype':'bfloat16'}
   for i in range(2):
    with self.assertRaises(EDFExportError):_compile_kernel(('linear',[x,w],d))
   self.assertEqual(compiler.call_count,1)
 def test_identical_local_rejection_is_not_recompiled(self):
  with tempfile.TemporaryDirectory() as d,patch('importlib.metadata.version',return_value='test'),patch('subprocess.check_output',return_value='test compiler'),patch('tplmachine.tcl_compiler.compile_source',side_effect=rejection()) as compiler:
   spec={'shape':[2,8],'stride':[8,1],'dtype':'float32'};request=('pointwise',[spec],d,{'operation':'neg'})
   for i in range(2):
    with self.assertRaises(EDFExportError):_compile_kernel(request)
   self.assertEqual(compiler.call_count,1)
   changed=('pointwise',[dict(spec,shape=[3,8])],d,{'operation':'neg'})
   with self.assertRaises(EDFExportError):_compile_kernel(changed)
   self.assertEqual(compiler.call_count,2)
 def test_environment_failure_is_retried(self):
  with tempfile.TemporaryDirectory() as d,patch('importlib.metadata.version',return_value='test'),patch('subprocess.check_output',return_value='test compiler'),patch('tplmachine.tcl_compiler.compile_source',side_effect=FileNotFoundError('compiler absent')) as compiler:
   request=('pointwise',[{'shape':[8],'stride':[1],'dtype':'float32'}],d,{'operation':'neg'})
   for i in range(2):
    with self.assertRaises(FileNotFoundError):_compile_kernel(request)
   self.assertEqual(compiler.call_count,2)

 def test_unclassified_failure_and_timeout_are_retried(self):
  for code in ('TCL_COMPILE_FAILED','TCL_COMPILE_TIMEOUT'):
   with tempfile.TemporaryDirectory() as d,patch('importlib.metadata.version',return_value='test'),patch('subprocess.check_output',return_value='test compiler'),patch('tplmachine.tcl_compiler.compile_source',side_effect=EDFExportError(code,'transient')) as compiler:
    request=('pointwise',[{'shape':[8],'stride':[1],'dtype':'float32'}],d,{'operation':'neg'})
    for _ in range(2):
     with self.assertRaises(EDFExportError):_compile_kernel(request)
    self.assertEqual(compiler.call_count,2)

 def test_explicit_retry_bypasses_known_rejection(self):
  import os
  with tempfile.TemporaryDirectory() as d,patch('importlib.metadata.version',return_value='test'),patch('subprocess.check_output',return_value='test compiler'),patch('tplmachine.tcl_compiler.compile_source',side_effect=rejection()) as compiler:
   request=('pointwise',[{'shape':[8],'stride':[1],'dtype':'float32'}],d,{'operation':'neg'})
   with self.assertRaises(EDFExportError):_compile_kernel(request)
   with patch.dict(os.environ,{'FURYNO5_RETRY_REJECTED':'1'}):
    with self.assertRaises(EDFExportError):_compile_kernel(request)
   self.assertEqual(compiler.call_count,2)

 def test_split_time_budget_stop_is_not_a_reusable_rejection(self):
  # A kernel stopped by the per-kernel split time budget may compile given more time.
  def budget_stop():
   error=EDFExportError('TCL_COMPILE_FAILED','Compilation failed: compile time budget exceeded (601 > 600 s)')
   error.deterministic=True
   return error
  with tempfile.TemporaryDirectory() as d,patch('importlib.metadata.version',return_value='test'),patch('subprocess.check_output',return_value='test compiler'),patch('tplmachine.tcl_compiler.compile_source',side_effect=budget_stop()) as compiler:
   request=('pointwise',[{'shape':[8],'stride':[1],'dtype':'float32'}],d,{'operation':'neg'})
   for _ in range(2):
    with self.assertRaises(EDFExportError) as caught:_compile_kernel(request)
    self.assertTrue(caught.exception.deterministic)  # split retry still sees it
   self.assertEqual(compiler.call_count,2)
   self.assertEqual(list((Path(d)/'kernel-index').glob('*.rejected.json')),[])
   # A budget stop recorded by an older FuryNo5 is not reused either.
   import json
   from hashlib import sha256 as _s
   receipt=next((Path(d)/'kernel-index').glob('*.lock')).with_suffix('.rejected.json')
   receipt.write_text(json.dumps({'deterministic':True,'code':'TCL_COMPILE_FAILED',
                                  'error':'Compilation failed: compile time budget exceeded (601 > 600 s)'}))
   with self.assertRaises(EDFExportError):_compile_kernel(request)
   self.assertEqual(compiler.call_count,3)
