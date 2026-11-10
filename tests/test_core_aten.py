import tempfile, unittest
from pathlib import Path
from tplmachine.io import digest, write_json, read_json
from tplmachine.research.core_aten import report, inference_scope, markdown

class CoreCoverage(unittest.TestCase):
    def baseline(self, root):
        rows=[{'operator':op,'scope':inference_scope(op)} for op in
              ('aten.add.Tensor','aten.gather.default','aten.threshold_backward.default')]
        path=root/'baseline.json'
        write_json(path,{'schema':'tclmachine.core-aten-baseline.v1','torch_version':'test',
                         'operators':rows,'operators_sha256':digest(rows)})
        return path

    def case(self, root, case, model, rows):
        folder=root/case/'model.fxb.plan';folder.mkdir(parents=True)
        write_json(folder/'operator-inventory.json', {'nodes':rows})
        write_json(folder.parent/'result.json', {'identity':{'model_id':model},'status':'blocked'})

    def row(self, op, admission):
        return {'operator':op,'node':'x','admission':admission,'admission_reason':'guard mismatch'}

    def test_model_breadth_beats_one_large_model_and_dependencies_are_not_rules(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);baseline=self.baseline(root);campaign=root/'cohort'
            self.case(campaign,'a','one',[self.row('aten.add.Tensor','rule_or_contract_gap')]*100+
                      [self.row('aten.gather.default','rule_or_contract_gap'),self.row('aten.div.Tensor','binding_dependency')])
            self.case(campaign,'b','two',[self.row('aten.gather.default','rule_or_contract_gap')])
            value=report(baseline,[campaign,campaign])
            self.assertEqual(value['priority'][0]['operator'],'aten.gather.default')
            self.assertEqual(value['summary']['observed_models'],2)
            self.assertEqual(value['summary']['captured_cases'],2)
            self.assertFalse(any(r['operator']=='aten.div.Tensor' for r in value['priority']))
            self.assertEqual(value['summary']['inference_core_overloads'],2)
            self.assertIn('aten.threshold_backward.default',markdown(value))

    def test_repeated_shapes_cannot_inflate_model_frequency_or_unknown_support(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);baseline=self.baseline(root);campaign=root/'cohort'
            for case,count in [('a',2),('b',3)]:
                self.case(campaign,case,'same',[self.row('aten.gather.default','rule_or_contract_gap')]*count)
            self.case(campaign,'control','synthetic',[self.row('aten.add.Tensor','metadata_admitted')])
            value=report(baseline,[campaign],exclude_cases=['control'])
            row=next(r for r in value['operators'] if r['operator']=='aten.gather.default')
            self.assertEqual(row['occurrences'],3);self.assertEqual(row['observed_models'],1)
            row=next(r for r in value['operators'] if r['operator']=='aten.add.Tensor')
            self.assertEqual(row['status'],'unknown');self.assertEqual(row['npu_feature_cases'],0)

    def test_absent_capture_and_legacy_unknown_are_visible(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);baseline=self.baseline(root);campaign=root/'cohort'
            self.case(campaign,'legacy','legacy',[{'operator':'aten.add.Tensor','node':'a'}])
            write_json(campaign/'missing/result.json',{'status':'fixture_failed','error':'not cached'})
            value=report(baseline,[campaign]);self.assertEqual(value['summary']['cases_without_inventory'],1)
            row=next(r for r in value['operators'] if r['operator']=='aten.add.Tensor')
            self.assertEqual(row['unknown_admission_occurrences'],1);self.assertEqual(row['status'],'unknown')

    def test_evidence_requires_numerical_repeated_trace_and_matching_inventory(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);baseline=self.baseline(root);cohort=root/'cohort'
            self.case(cohort,'a','one',[self.row('aten.add.Tensor','metadata_admitted')])
            proof=root/'proof';write_json(proof/'yes/model.fxb.plan/operator-inventory.json',
                                         {'nodes':[self.row('aten.add.Tensor','metadata_admitted')]})
            cases=[{'case':'yes','status':'passed','repeats':5,'npu_task_events':10,
                    'tolerance':{'atol':0,'rtol':0},'evidence_root':str(proof)}]
            path=root/'evidence.json';write_json(path,{'cases':cases})
            value=report(baseline,[cohort],evidence=path)
            row=next(r for r in value['operators'] if r['operator']=='aten.add.Tensor')
            self.assertEqual(row['status'],'feature_verified_with_limits')
            self.assertEqual(row['hardware_support'],'not_established_for_all_signatures')
            cases[0]['npu_task_events']=0;write_json(path,{'cases':cases})
            value=report(baseline,[cohort],evidence=path)
            self.assertEqual(len(value['skipped_evidence']),1)
            self.assertEqual(next(r for r in value['operators'] if r['operator']=='aten.add.Tensor')['status'],'metadata_admitted_only')
            cases[0]['npu_task_events']=10;write_json(path,{'cases':cases,'sdk':'old'})
            b=read_json(baseline);b['furiosa_torch_version']='current';write_json(baseline,b)
            value=report(baseline,[cohort],evidence=path)
            self.assertIn('SDK differs',value['skipped_evidence'][0]['reason'])

    def test_modified_baseline_is_rejected_and_eval_dropout_is_not_excluded(self):
        self.assertEqual(inference_scope('aten.native_dropout.default'),'conditional_inference')
        self.assertEqual(inference_scope('aten.detach.default'),'inference')
        self.assertEqual(inference_scope('<built-in function getitem>'),'inference')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);path=self.baseline(root);value=read_json(path)
            value['operators'].pop();write_json(path,value)
            with self.assertRaisesRegex(ValueError,'modified'):report(path,[])
