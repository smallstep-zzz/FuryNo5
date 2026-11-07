import tempfile,unittest,concurrent.futures
from pathlib import Path
from tplmachine.research.fixtures import store_tensor,save_fixture,load_fixture

class AtomicFixtureTest(unittest.TestCase):
 def test_concurrent_same_content_is_immutable(self):
  import torch
  with tempfile.TemporaryDirectory() as d:
   x=torch.arange(1024,dtype=torch.float32)
   with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    refs=list(pool.map(lambda _:store_tensor(x,d),range(32)))
   self.assertEqual(len({r['sha256'] for r in refs}),1)
   self.assertEqual(len({r['path'] for r in refs}),1)
   p=Path(d)/'fixture.pt';save_fixture([x],x+1,p,d)
   torch.testing.assert_close(load_fixture(p)['args'][0],x)
   self.assertFalse(list(Path(d).rglob('.tensor-*')))
 def test_corrupt_content_does_not_become_valid_with_new_file_hash(self):
  import torch
  from tplmachine.io import file_digest,InputError
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'fixture.pt';x=torch.ones(8);save_fixture([x],x,p,d)
   data=torch.load(p,weights_only=True);r=data['args_refs'][0]
   torch.save(torch.zeros(8),r['path']);r['sha256']=file_digest(r['path']);torch.save(data,p)
   with self.assertRaisesRegex(InputError,'content integrity'):load_fixture(p)

# Independent OS processes must see the same immutable serialized object too.
def write_shared_tensor(root):
 import torch
 return store_tensor(torch.arange(4096,dtype=torch.float32),root)

class MultiprocessFixtureTest(unittest.TestCase):
 def test_concurrent_process_writers(self):
  import multiprocessing
  with tempfile.TemporaryDirectory() as d:
   with concurrent.futures.ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
    refs=list(pool.map(write_shared_tensor,[d]*6))
   self.assertEqual(len({r['sha256'] for r in refs}),1)
   self.assertEqual(len({r['path'] for r in refs}),1)

class ImmutableDigestCacheTests(unittest.TestCase):
 def test_unchanged_store_reuses_hash_but_validation_reads_fresh(self):
  import torch
  from unittest.mock import patch
  from tplmachine.research import fixtures
  with tempfile.TemporaryDirectory() as d:
   fixtures.stored_digest.cache_clear();x=torch.ones(1024)
   with patch.object(fixtures,'file_digest',wraps=fixtures.file_digest) as digest:
    first=fixtures.store_tensor(x,d);second=fixtures.store_tensor(x,d);self.assertEqual(first,second);self.assertEqual(digest.call_count,1)
    torch.save(torch.zeros(1024),first['path']);fixtures.store_tensor(x,d);self.assertEqual(digest.call_count,2)
