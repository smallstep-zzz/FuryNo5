import os,tempfile,unittest
from unittest.mock import patch
from tplmachine.research.storage import admit
from tplmachine.io import InputError

class FastAdmissionTests(unittest.TestCase):
 def test_conservative_bound_keeps_cap_and_reserve(self):
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TPL_DATA_ROOT':d,'TPL_EXTRA_DATA_ROOTS':'','TPL_DATA_LIMIT_BYTES':'5000','TPL_DISK_GUARDS':'{}'}),patch('tplmachine.research.storage.sys.platform','linux'),patch('tplmachine.research.storage.RESERVE_BYTES',100),patch('tplmachine.research.storage.subprocess.check_output',return_value='4096\t'+d+'\n'):
   self.assertEqual(admit(d)['logical_file_bytes'],4096)
   with self.assertRaises(InputError):admit(d,805)
