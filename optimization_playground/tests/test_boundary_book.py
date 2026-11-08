import unittest
from optimization_playground.boundary_book import graph_for
from optimization_playground.device_graph import graph_view,region_contract

class BoundaryBook(unittest.TestCase):
 def test_two_blocks_are_distinct_and_intermediate_does_not_escape(self):
  g=graph_for((1,128,256),{'test':'device'})
  self.assertEqual(len(g['nodes']),10);self.assertEqual(len(g['inputs']),7)
  self.assertNotIn('x2',g['inputs']);self.assertEqual(g['outputs'],['down2'])
  v,s,c,_=graph_view(g);_,inputs,outputs,_=region_contract(v,s,c,[n['id'] for n in v['nodes']])
  self.assertEqual(len(inputs),7);self.assertEqual(outputs,['down2'])
  self.assertFalse(g['preconditions']['custom_tcl_verified_gain'])

if __name__=='__main__':unittest.main()
