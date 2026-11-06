import tempfile,unittest
from dataclasses import asdict
from tplmachine.research.pipeline import candidate_jobs
from tplmachine.research.rules import SchedulePlan
from tplmachine.io import InputError

class SelectionTest(unittest.TestCase):
 def test_reproduce_only_known_requested_plan(self):
  c={'family':'gated_mlp','state':'stateless','attributes':{'rows':1,'hidden':16,'intermediate':32,'activation':'silu'},'inputs':[{'shape':[1,16],'stride':[16,1],'dtype':'float32'}],'outputs':[{'shape':[1,16],'dtype':'float32'}]}
  q={'contract':c,'query_id':'a','fixture_sha256':'b'}
  with tempfile.TemporaryDirectory() as d:
   jobs=candidate_jobs(q,d,6,selected_plans=[asdict(SchedulePlan(partitioned=True))])
   self.assertEqual(len(jobs),1);self.assertTrue(jobs[0]['plan']['partitioned'])
   with self.assertRaises(InputError):candidate_jobs(q,d,6,selected_plans=[asdict(SchedulePlan(split=99))])
