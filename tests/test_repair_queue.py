import tempfile,unittest
from pathlib import Path
from tplmachine.io import write_json
from tplmachine.research.repair_queue import build,dependency_report,contract_families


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


class DependencyRepairQueue(unittest.TestCase):
    def inventory(self,graph,failures):
        return {'dependency_graph':graph,'nodes':[{'node':name,'operator':'aten.add.Tensor',
            'admission':kind,'admission_reason':'explicit packing required for noncontiguous tensors'}
            for name,kind in failures.items()]}

    def test_admitted_bridge_preserves_downstream_local_contract(self):
        value=dependency_report(self.inventory({'input':[],'a':['input'],'bridge':['a'],'b':['bridge']},
            {'a':'rule_or_contract_gap','b':'rule_or_contract_gap'}))
        self.assertEqual(value['root_frontier_nodes'],1)
        self.assertEqual(value['downstream_local_gap_nodes'],1)
        self.assertEqual(value['frontiers'][0]['potentially_affected_blocked_nodes'],2)
        downstream=next(g for g in value['mechanism_groups'] if g['dependency_class']=='downstream_local_gap')
        self.assertEqual(downstream['root_set'],['a'])
        self.assertIn('packing',downstream['local_contracts'][0]['reason'])
        self.assertIsNone(value['independent_root_cause_count'])

    def test_repair_families_deduplicate_fx_names_across_separate_dag_roots(self):
        inventory=self.inventory({'left':[],'right':[]},
            {'left':'rule_or_contract_gap','right':'rule_or_contract_gap'})
        for row in inventory['nodes']:
            row['admission_reason']=row['node']+': explicit packing required for noncontiguous tensors'
            row['inputs']=[{'name':row['node']+'_input','kind':'user_input','user_index':1,
                            'shape':[2,4],'dtype':'bfloat16','stride':[1,2]}]
            row['output']={'shape':[2,4],'dtype':'bfloat16','stride':[4,1],'source_pos':row['node']}
        report=dependency_report(inventory)
        self.assertEqual(len(report['mechanism_groups']),2)
        self.assertEqual(len(report['repair_families']),1)
        self.assertEqual((report['repair_family_count'],report['typed_contract_variant_count']),(1,1))
        family=report['repair_families'][0]
        self.assertEqual((family['node_count'],family['unique_signature_count']),(2,1))
        contract=family['representatives'][0]['contract']
        self.assertEqual(contract['operation_attributes'],'unknown')
        self.assertEqual(set(contract['inputs'][0]),{'shape','dtype','stride'})
        self.assertNotIn('left',str(contract));self.assertNotIn('right',str(contract))
        self.assertIn('not established',family['metadata_hypothesis'])

    def test_repair_families_preserve_dtype_and_known_operation_variants(self):
        inventory=self.inventory({}, {name:'rule_or_contract_gap' for name in ('a','b','c')})
        for row,dtype,step in zip(inventory['nodes'],('bfloat16','float32','bfloat16'),(1,1,2)):
            row['inputs']=[{'shape':[2,4],'dtype':dtype,'stride':[4,1]}]
            row['output']={'shape':[2,4],'dtype':dtype}
            row['attributes']={'step':step,'source_pos':row['node']}
        family=contract_families(inventory)[0]
        self.assertEqual((family['node_count'],family['unique_signature_count']),(3,3))
        self.assertEqual(len(family['representatives']),2)
        self.assertTrue(all(r['contract']['output']['stride']=='unknown' for r in family['representatives']))
        self.assertTrue(all('source_pos' not in r['contract']['operation_attributes'] for r in family['representatives']))

    def test_repair_family_summary_is_available_without_dependency_edges(self):
        inventory=self.inventory({}, {'a':'rule_or_contract_gap','b':'binding_dependency'})
        del inventory['dependency_graph']
        report=dependency_report(inventory)
        self.assertEqual(report['status'],'unknown_dependencies')
        self.assertEqual(report['repair_families'],contract_families(inventory))
        self.assertEqual(report['repair_families'][0]['node_count'],2)

    def test_diamond_and_multiple_roots_do_not_double_count(self):
        graph={'input':[],'a':['input'],'b':['input'],'left':['a'],'right':['a'],'join':['left','right','b']}
        value=dependency_report(self.inventory(graph,{'a':'rule_or_contract_gap','b':'rule_or_contract_gap','join':'binding_dependency'}))
        self.assertEqual(value['root_frontier_nodes'],2)
        self.assertEqual(value['propagated_binding_symptom_nodes'],1)
        self.assertEqual(value['downstream_local_gap_nodes'],0)
        self.assertEqual([f['potentially_affected_blocked_nodes'] for f in value['frontiers']],[2,2])
        self.assertTrue(all(f['shared_affected_blocked_nodes']==1 for f in value['frontiers']))
        symptom=next(g for g in value['mechanism_groups'] if g['dependency_class']=='propagated_binding_symptom')
        self.assertEqual(symptom['root_set'],['a','b'])
        self.assertEqual(symptom['node_count'],1)

    def test_missing_edges_and_legacy_inventory_remain_unknown(self):
        inventory=self.inventory({'a':['missing'],'b':['a']},{'a':'rule_or_contract_gap','b':'rule_or_contract_gap'})
        value=dependency_report(inventory)
        self.assertEqual(value['status'],'partial_dependencies')
        self.assertEqual(value['unknown_dependency_nodes'],2)
        self.assertEqual(value['root_frontier_nodes'],0)
        del inventory['dependency_graph']
        value=dependency_report(inventory)
        self.assertEqual(value['status'],'unknown_dependencies')
        self.assertEqual(value['unknown_dependency_nodes'],2)
        self.assertEqual(value['mechanism_groups'][0]['mechanism_evidence'],'heuristic')

    def test_optional_existing_manifest_uses_same_analysis(self):
        inventory=self.inventory({}, {'a':'rule_or_contract_gap','b':'rule_or_contract_gap'})
        del inventory['dependency_graph']
        manifest={'nodes':[{'name':'a','argsrefs':[]},{'name':'b','argsrefs':['a']}]}
        value=dependency_report(inventory,manifest)
        self.assertEqual(value['status'],'complete_dependencies')
        self.assertEqual(value['root_frontier_nodes'],1)
        self.assertEqual(value['downstream_local_gap_nodes'],1)
        nested=[{'name':'a','args':[],'kwargs':{}},
                {'name':'b','args':[[{'node':'a'}]],'kwargs':{'extra':{'node':'a'}}}]
        self.assertEqual(dependency_report(inventory,nested),value)

    def test_build_reads_additive_inventory_without_new_required_input(self):
        with tempfile.TemporaryDirectory() as directory:
            plan=Path(directory)/'case/model.fxb.plan';plan.mkdir(parents=True)
            write_json(plan/'preflight.json',{'status':'blocked','counts':{'aten.add.Tensor':1}})
            write_json(plan/'failure-groups.json',[{'op':'aten.add.Tensor','node':'a','reason':'gap','occurrences':1}])
            write_json(plan/'operator-inventory.json',self.inventory({'x':[],'a':['x']},{'a':'rule_or_contract_gap'}))
            value=build(directory)
            self.assertEqual(value['root_cause_count'],value['triage_group_count'])
            self.assertEqual(value['dependency_analysis'][0]['root_frontier_nodes'],1)
            self.assertTrue(value['dependency_analysis'][0]['inventory_sha256'])

    def test_cycle_is_invalid_and_not_reported_as_a_root(self):
        value=dependency_report(self.inventory({'a':['b'],'b':['a']},{'a':'rule_or_contract_gap','b':'binding_dependency'}))
        self.assertEqual(value['status'],'invalid_dependency_graph')
        self.assertEqual(value['unknown_dependency_nodes'],2)
        self.assertEqual(value['frontiers'],[])

    def test_optional_manifest_mismatched_operator_is_unknown_not_a_root(self):
        inventory=self.inventory({}, {'a':'rule_or_contract_gap'})
        del inventory['dependency_graph']
        manifest=[{'name':'a','target':'aten.mm.default','args':[]}]
        value=dependency_report(inventory,manifest)
        self.assertEqual(value['status'],'invalid_dependency_graph')
        self.assertEqual(value['unknown_dependency_nodes'],1)
        self.assertFalse(value['frontiers'])

    def test_fail_fast_legacy_inventory_has_unknown_admission(self):
        value=dependency_report({'nodes':[{'node':'a','operator':'aten.add.Tensor'}],
                                 'dependency_graph':{'a':[]}})
        self.assertEqual(value['status'],'unknown_admission')
        self.assertIsNone(value['blocked_nodes'])
        self.assertFalse(value['frontiers'])
