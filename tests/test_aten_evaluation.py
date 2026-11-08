import unittest
from tests.evaluate_aten_translation import isolated_integration_evidence
class IntegrationEvidenceTests(unittest.TestCase):
 def rows(self):
  return [{'node':name,'coverage':{'expected_invocations':1,'unknown_graphs':0,'npu_tasks':2,'event_uids':['0']},'cpu_routes':0} for name in ('one','two')]
 def test_reused_uid_proves_each_only_in_isolated_scopes(self):
  x=isolated_integration_evidence(self.rows(),['one','two'],True)
  self.assertEqual(x['status'],'passed');self.assertEqual(x['confirmed_graph_calls'],2)
 def test_missing_graph_cpu_route_or_bad_numbers_fail(self):
  rows=self.rows()
  self.assertEqual(isolated_integration_evidence(rows[:1],['one','two'],True)['status'],'failed')
  self.assertEqual(isolated_integration_evidence(rows,['one','two'],False)['status'],'failed')
  rows[0]['cpu_routes']=1
  self.assertEqual(isolated_integration_evidence(rows,['one','two'],True)['status'],'failed')
if __name__=='__main__':unittest.main()
