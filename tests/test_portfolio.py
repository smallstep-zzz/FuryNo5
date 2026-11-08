import tempfile,unittest
from unittest.mock import patch
from tplmachine.research.portfolio import enqueue,connect,drain
from tplmachine.io import InputError
class Portfolio(unittest.TestCase):
 def test_contract_dedup_not_model_name_and_no_serving_mutation(self):
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.torch_backend.environment',return_value={'sdk':'test'}):
   a=enqueue(d,[1,128,256],'modelA');b=enqueue(d,[1,128,256],'modelB');self.assertEqual(a,b)
   db=connect(d);self.assertEqual(db.execute('select count(*) from tasks').fetchone()[0],1);db.close()
 def test_memory_and_shape_gate(self):
  with tempfile.TemporaryDirectory() as d:
   for shape in ([1,9000,9000],[0,128,256],[100,128,256]):
    with self.assertRaises(InputError):enqueue(d,shape,'bad')
 def test_empty_queue_is_not_fake_measurement(self):
  with tempfile.TemporaryDirectory() as d:
   r=drain(d);self.assertEqual(r['results'],[]);self.assertFalse(r['runtime_promotion'])
 def test_changed_exact_registry_contract_retunes_only_that_contract(self):
  from tplmachine.io import read_json,write_json,digest
  from pathlib import Path
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.torch_backend.environment',return_value={'sdk':'test'}):
   a=enqueue(d,[1,128,256],'A');b=enqueue(d,[1,64,128],'B')
   db=connect(d);task=__import__('json').loads(db.execute('select spec from tasks where id=?',(a,)).fetchone()[0]);contract={k:task[k] for k in ('shape','family','dtype','rounding')};db.close()
   write_json(Path(d)/'implementations.json',[{'id':'new-tcl','contract':contract,'compiler':digest({'sdk':'test'}),'source_hash':'v2'}])
   aa=enqueue(d,[1,128,256],'A');bb=enqueue(d,[1,64,128],'B')
   self.assertNotEqual(a,aa);self.assertEqual(b,bb);self.assertEqual(aa,enqueue(d,[1,128,256],'C'))
