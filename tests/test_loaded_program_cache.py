import sys,types,unittest
from unittest.mock import patch
from tplmachine.research.adaptive_sdk import _program
class LoadedCache(unittest.TestCase):
 def test_exact_loaded_object_skips_file_io_but_not_abi_check(self):
  value=object();r={'key':'key','artifact_sha256':'sha','runtime_binding':'abi'}
  session={'abi':'abi','programs':{('key','sha','abi'):value}}
  ft=types.ModuleType('furiosa.torch');parent=types.ModuleType('furiosa');parent.torch=ft
  with patch.dict(sys.modules,{'furiosa':parent,'furiosa.torch':ft}),patch('tplmachine.research.adaptive_sdk._compiled',side_effect=AssertionError('loaded objects need no disk reread')):
   self.assertIs(_program(r,session),value)
   with self.assertRaises(ValueError):_program(dict(r,runtime_binding='wrong'),session)
