import os,tempfile,unittest
from unittest.mock import patch
from furyno5.research.storage import admit
from furyno5.io import InputError

class FastAdmissionTests(unittest.TestCase):
 def test_conservative_bound_keeps_cap_and_reserve(self):
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{'TPL_DATA_ROOT':d,'TPL_EXTRA_DATA_ROOTS':'','TPL_DATA_LIMIT_BYTES':'5000','TPL_DISK_GUARDS':'{}'}),patch('furyno5.research.storage.sys.platform','linux'),patch('furyno5.research.storage.RESERVE_BYTES',100),patch('furyno5.research.storage.subprocess.check_output',return_value='4096\t'+d+'\n'):
   self.assertEqual(admit(d)['logical_file_bytes'],4096)
   with self.assertRaises(InputError):admit(d,805)
