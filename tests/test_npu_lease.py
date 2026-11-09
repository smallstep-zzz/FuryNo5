import fcntl,os,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.research.npu_lease import npu_lease
class Lease(unittest.TestCase):
 def test_inherited_lease_checks_inode_and_does_not_unlock_parent(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'npu.lock';other=Path(d)/'other.lock';other.touch()
   with p.open('a') as owner,patch.dict(os.environ,{'FXBEX_NPU_LOCK_FD':str(owner.fileno())}),patch('tplmachine.research.npu_lease.canonical_path',return_value=p):
    fcntl.flock(owner,fcntl.LOCK_EX)
    with npu_lease() as result:self.assertEqual(result['source'],'inherited scheduler lease')
    with p.open('a') as challenger:
     with self.assertRaises(BlockingIOError):fcntl.flock(challenger,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with patch('tplmachine.research.npu_lease.canonical_path',return_value=other):
     with self.assertRaises(RuntimeError):
      with npu_lease():pass
 def test_contention_waits_then_acquires_instead_of_eagain(self):
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True),patch('tplmachine.research.npu_lease.canonical_path',return_value=Path(d)/'npu.lock'):
   p=Path(d)/'npu.lock';owner=p.open('a');fcntl.flock(owner,fcntl.LOCK_EX);started=threading.Event();done=threading.Event();rows=[]
   def acquire():
    started.set()
    with npu_lease() as result:rows.append(result['wait_s'])
    done.set()
   t=threading.Thread(target=acquire);t.start();self.assertTrue(started.wait(1));self.assertFalse(done.wait(.05));owner.close()
   self.assertTrue(done.wait(2));t.join();self.assertGreaterEqual(rows[0],.04)
