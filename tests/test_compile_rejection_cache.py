"""Exact-contract compile failures are reusable; environment failures are not."""
import tempfile,unittest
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
