import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.io import write_json,read_json,InputError
from tplmachine.research.portfolio_binding import seal,load
class Binding(unittest.TestCase):
 def fixture(self,p):
  (p/'torch_joint.runnable').write_bytes(b'unit')
  write_json(p/'result.json',{'status':'passed','selected':'torch_joint','shape':[1,4,8],'environment':{'sdk':'test'},'fixture_sha256':'fixture',
   'proofs':{'torch_joint':{'numerical':{'passed':True},'stages':[{'coverage':{'unknown_graphs':0},'cpu_routes':0}]}}})
 def test_measurement_and_seal_are_immutable(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.fixture(p);a=seal(p);self.assertEqual(a,seal(p))
   r=read_json(p/'result.json');r['shape']=[2,4,8];write_json(p/'result.json',r)
   with self.assertRaises(InputError):seal(p)
   with self.assertRaises(InputError):load(p)
 def test_unknown_trace_cannot_be_sealed(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.fixture(p);r=read_json(p/'result.json');r['proofs']['torch_joint']['stages'][0]['coverage']['unknown_graphs']=1;write_json(p/'result.json',r)
   with self.assertRaises(InputError):seal(p)
