import tempfile,unittest
from pathlib import Path
from tplmachine.io import write_sample_index,iter_sample_index,read_json,write_json,InputError
class SampleIndex(unittest.TestCase):
 def test_shards_preserve_rows_and_strict_reader(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'sample_index.json';rows=[{'key':str(i),'contexts':[{'shape':[1,2,3],'model':'model'}]} for i in range(20)]
   write_sample_index(p,rows,shard_bytes=800)
   self.assertEqual(read_json(p)['schema'],'tclmachine.sample-index-shards.v1')
   self.assertEqual(list(iter_sample_index(p)),rows)
 def test_shard_cannot_escape_directory(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'index.json';write_json(p,{'schema':'tclmachine.sample-index-shards.v1','shards':['../secret']})
   with self.assertRaises(InputError):list(iter_sample_index(p))
