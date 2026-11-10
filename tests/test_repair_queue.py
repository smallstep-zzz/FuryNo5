import tempfile,unittest
from pathlib import Path
from tplmachine.io import write_json
from tplmachine.research.repair_queue import build


class RepairQueue(unittest.TestCase):
    def test_fx_value_names_do_not_duplicate_one_layout_repair(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'one/model.fxb.plan';p.mkdir(parents=True)
            write_json(p/'preflight.json',{'status':'blocked'})
            write_json(p/'failure-groups.json',[
                {'op':'aten.add.Tensor','node':name,'reason':name+': explicit packing required for noncontiguous tensors','occurrences':2}
                for name in ('mul_1','transpose_7')])
            value=build(root)
            self.assertEqual(value['root_cause_count'],1)
            self.assertEqual(value['tasks'][0]['occurrences'],4)
            self.assertIn('mul_1:',value['tasks'][0]['cases'][0]['observed_reason'])

    def test_all_groups_are_kept_and_shared_failures_deduplicate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for case in ('one','two'):
                p=root/case/'model.fxb.plan';p.mkdir(parents=True)
                g={'op':'aten.conv1d.default','reason':'shared','occurrences':2}
                write_json(p/'preflight.json',{'status':'blocked','failure_groups':[g],'distinct_failure_groups':2})
                write_json(p/'failure-groups.json',[g,{'op':'aten.arange.default','reason':'static','occurrences':1}])
            q=build(root);self.assertEqual(q['root_cause_count'],2)
            self.assertEqual(q['tasks'][0]['operator'],'aten.conv1d.default')
            self.assertEqual(q['tasks'][0]['occurrences'],4);self.assertFalse(q['incomplete_group_cases'])
    def test_default_frequency_uses_distinct_model_ids_not_repeated_shapes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for case,model,ops in [('one','A',[('aten.add.Tensor',1000),('aten.cat.default',1)]),
                                  ('two','A',[('aten.add.Tensor',1000)]),('three','B',[('aten.cat.default',1)])]:
                p=root/case/'model.fxb.plan';p.mkdir(parents=True)
                write_json(p.parent/'result.json',{'identity':{'model_id':model}})
                write_json(p/'preflight.json',{'status':'blocked'})
                write_json(p/'failure-groups.json',[{'op':op,'reason':'missing','occurrences':n} for op,n in ops])
            rows=build(root)['tasks']
            self.assertEqual(rows[0]['operator'],'aten.cat.default')
            self.assertEqual([r['observed_model_count'] for r in rows],[2,1])
    def test_truncated_legacy_and_binding_failures_remain_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'one/model.fxb.plan';p.mkdir(parents=True)
            write_json(p/'preflight.json',{'status':'blocked','failure_groups':[],'distinct_failure_groups':3})
            q=root/'two/model.fxb.plan';q.mkdir(parents=True)
            write_json(q/'preflight.json',{'status':'blocked','code':'LAYOUT_UNSUPPORTED','error':'packing needed'})
            r=build(root);self.assertEqual(r['incomplete_group_cases'],['one'])
            self.assertEqual(r['tasks'][0]['operator'],'binding')

    def test_corpus_frequency_overrides_easy_first_and_excludes_training(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'one/model.fxb.plan';p.mkdir(parents=True)
            write_json(p/'preflight.json',{'status':'blocked'})
            write_json(p/'failure-groups.json',[
                {'op':'aten.arange.default','reason':'static','occurrences':20},
                {'op':'aten.softmax.int','reason':'missing','occurrences':2},
                {'op':'aten.threshold_backward.default','reason':'missing','occurrences':10},
                {'op':'aten.add.Tensor','reason':'upstream tensor binding unavailable','category':'binding_dependency'}])
            coverage=root/'coverage.json';write_json(coverage,{'schema':'tclmachine.core-aten-coverage.v1',
                'priority':[{'operator':'aten.softmax.int'},{'operator':'aten.arange.default'}]})
            value=build(root,coverage)
            self.assertEqual(value['tasks'][0]['operator'],'aten.softmax.int')
            self.assertEqual(value['tasks'][-1]['category'],'binding_dependency')
            self.assertEqual(len(value['excluded_training_groups']),1)
            self.assertFalse(any('backward' in r['operator'] for r in value['tasks']))
