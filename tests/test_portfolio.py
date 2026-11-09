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
 def test_superseded_pending_versions_do_not_consume_execution_budget(self):
  from pathlib import Path
  from tplmachine.io import write_json,digest
  import json
  with tempfile.TemporaryDirectory() as d,patch('tplmachine.torch_backend.environment',return_value={'sdk':'test'}):
   old=enqueue(d,[1,128,256],'A');db=connect(d);t=json.loads(db.execute('select spec from tasks where id=?',(old,)).fetchone()[0]);db.close()
   c={k:t[k] for k in ('shape','family','dtype','rounding')}
   write_json(Path(d)/'implementations.json',[{'id':'unbound-new','contract':c,'compiler':digest({'sdk':'test'}),'source_hash':'new'}])
   new=enqueue(d,[1,128,256],'A');r=drain(d,limit=1)
   self.assertEqual(r['results'][0]['status'],'blocked')
   db=connect(d);states=dict(db.execute('select id,status from tasks'));db.close();self.assertEqual(states[old],'superseded');self.assertEqual(states[new],'blocked')
