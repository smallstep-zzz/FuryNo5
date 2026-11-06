import json,os,tempfile,types,unittest
from unittest.mock import patch
from tplmachine.research.storage import physical_guard
from tplmachine.io import InputError

class PhysicalGuardTests(unittest.TestCase):
 def test_free_space_and_incoming_reserve(self):
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TPL_DISK_GUARDS':json.dumps({d:20})}),patch('tplmachine.research.storage.shutil.disk_usage',return_value=types.SimpleNamespace(free=30)):
   self.assertEqual(physical_guard(d,10)[0]['free_bytes'],30)
   with self.assertRaisesRegex(InputError,'Physical disk reserve'):physical_guard(d,11)
 def test_no_implicit_local_machine_policy(self):
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TPL_DISK_GUARDS':'{}'}):self.assertEqual(physical_guard(d),[])
