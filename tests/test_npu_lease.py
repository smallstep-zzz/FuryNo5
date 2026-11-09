import fcntl,os,tempfile,threading,unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.research.npu_lease import npu_lease,process_owners,external_owners
class ProcessMapping(unittest.TestCase):
 def test_empty_self_foreign_and_duplicate_rows(self):
  header='| PID | NPU core | CMD |\n'
  self.assertEqual(process_owners(header),[])
  text=header+f'| {os.getpid()} | npu2:[0, 7] | self |\n| 123 | npu2:[0, 3] | api |\n| 123 | npu2:[4, 7] | api |'
  self.assertEqual(process_owners(text),[123])
 def test_unknown_format_fails_closed(self):
  for text in ('driver error','| PID | NPU core | CMD |\n| unknown | npu2:[0, 7] | api |'):
   with self.assertRaises(BlockingIOError):process_owners(text)
 def test_smi_failure_is_resource_error(self):
  with patch('tplmachine.research.npu_lease.subprocess.check_output',side_effect=FileNotFoundError('smi')):
   with self.assertRaises(BlockingIOError):external_owners()
class Lease(unittest.TestCase):
 def setUp(self):
  p=patch('tplmachine.research.npu_lease.external_owners',return_value=[]);p.start();self.addCleanup(p.stop)
 def test_foreign_owner_blocks_before_any_device_work(self):
  with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,{},clear=True),patch('tplmachine.research.npu_lease.canonical_path',return_value=Path(d)/'npu.lock'),patch('tplmachine.research.npu_lease.external_owners',return_value=[123]):
   with self.assertRaises(BlockingIOError):
    with npu_lease():self.fail('must not admit a model')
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
