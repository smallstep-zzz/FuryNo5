import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.io import write_json
from tplmachine.research.l2_handoff import gate

class HandoffTest(unittest.TestCase):
 def test_failed_canary_never_advances(self):
  with patch('tplmachine.research.l2_handoff.wait',return_value={'status':'failed','returncode':2}):
   self.assertFalse(gate('/unused','/unused')[0])
 def test_requires_both_measured_families(self):
  with tempfile.TemporaryDirectory() as d, patch('tplmachine.research.l2_handoff.wait',return_value={'status':'completed','returncode':0}):
   for i,f in enumerate(('gated_mlp','conv_bn_relu')):
    p=Path(d)/'runs/q/prepared'/str(i);p.mkdir(parents=True)
    write_json(p/'prepare.json',{'workload':{'contract':{'family':f}}})
    write_json(p/'measurement.json',{'status':'failed'})
   self.assertFalse(gate('job',d)[0])
   for p in Path(d).glob('runs/*/prepared/*/measurement.json'):write_json(p,{'status':'measured'})
   self.assertTrue(gate('job',d)[0])
