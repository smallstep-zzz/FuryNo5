import tempfile,unittest
from pathlib import Path
from tplmachine.io import write_json
from tplmachine.research.repair_queue import build


class RepairQueue(unittest.TestCase):
    def test_all_groups_are_kept_and_shared_failures_deduplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for case in ('one','two'):
                p=root/case/'model.fxb.plan';p.mkdir(parents=True)
                g={'op':'aten.conv1d.default','reason':'shared','occurrences':2}
                write_json(p/'preflight.json',{'status':'blocked','failure_groups':[g],'distinct_failure_groups':2})
                write_json(p/'failure-groups.json',[g,{'op':'aten.arange.default','reason':'static','occurrences':1}])
            q=build(root);self.assertEqual(q['root_cause_count'],2)
            self.assertEqual(q['tasks'][0]['operator'],'aten.arange.default')
            self.assertEqual(q['tasks'][1]['occurrences'],4);self.assertFalse(q['incomplete_group_cases'])
    def test_truncated_legacy_and_binding_failures_remain_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'one/model.fxb.plan';p.mkdir(parents=True)
            write_json(p/'preflight.json',{'status':'blocked','failure_groups':[],'distinct_failure_groups':3})
            q=root/'two/model.fxb.plan';q.mkdir(parents=True)
            write_json(q/'preflight.json',{'status':'blocked','code':'LAYOUT_UNSUPPORTED','error':'packing needed'})
            r=build(root);self.assertEqual(r['incomplete_group_cases'],['one'])
            self.assertEqual(r['tasks'][0]['operator'],'binding')
