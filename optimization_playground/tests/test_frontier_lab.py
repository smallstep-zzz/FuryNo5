"""Synthetic control-flow checks only: no SDK, NPU observations or training labels."""
import os
from pathlib import Path
import tempfile
import unittest

from optimization_playground.frontier_lab import run


def synthetic(payload):
    stage=payload['stage'];state=payload['state'];candidate=payload['candidate']
    if stage=='compile' and candidate['id']=='crash':
        os._exit(17)
    if stage=='gate':
        return {'status':'passed','key':state['key'],'numerical_ok':True,
                'npu_verified':True,'evidence_kind':'fresh_hardware'}
    if stage=='measure':
        return {'status':'passed','key':state['key'],'incumbent_key':state['incumbent']['key'],
                'evidence_kind':'fresh_hardware','paired_ns':[[100,70]]*state['requested_pairs']}
    return {'status':'passed','key':state['key']}


class FrontierIntegration(unittest.TestCase):
    def test_crash_does_not_block_other_candidate_or_graph(self):
        base={'id':'base','mechanism':'public','source':'synthetic-v1'}
        crash={'id':'crash','mechanism':'public','source':'synthetic-v1'}
        fast={'id':'fast','mechanism':'alternative','source':'synthetic-v1'}
        context={'environment':{'test_only':True},'contract':{'shape':[1,16]}}
        spec={'callback':__name__+':synthetic','budget_s_per_graph':10,
              'graphs':[{'id':'first','context':context,'baseline':base,'candidates':[crash,fast]},
                        {'id':'second','context':context,'baseline':base,'candidates':[]}]}
        with tempfile.TemporaryDirectory() as root:
            result=run(spec,Path(root)/'receipts')
        first,second=result['results']
        self.assertEqual(first['winner']['candidate']['id'],'fast')
        failed=next(r for r in first['candidates'] if r['candidate']['id']=='crash')
        self.assertEqual(failed['stages']['compile']['kind'],'crash')
        self.assertEqual(failed['status'],'pending')
        self.assertEqual(second['winner']['candidate']['id'],'base')
        self.assertFalse(result['runtime_promotion'])
        self.assertFalse(result['production_integration'])


if __name__=='__main__':unittest.main()
