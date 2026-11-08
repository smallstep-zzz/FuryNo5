import copy
import unittest
from tplmachine.io import InputError,digest
from optimization_playground.device_graph import graph_view,region_contract,plan


def spec(layout='plain'):return {'shape':[1,8],'dtype':'bfloat16','layout':layout}


def fixture():
    device={'architecture':'test-device-A','target':'unit-only','sdk':'test','compiler':'test','precision_policy':'bf16-rounding',
            'hardware_revision':'unit','driver':'unit','runtime':'unit','measurement_protocol':'unit'}
    graph={'device_sha256':digest(device),'inputs':{'x':spec()},'outputs':['b'],
           'state':'stateless','alias_policy':'fresh_outputs','precision':{'rounding':'bf16_each_node'},
           'nodes':[{'id':'a','operator':'unit.conv','family':'cnn','inputs':['x'],'output':spec(),'pure':True},
                    {'id':'b','operator':'unit.pool','family':'pooling','inputs':['a'],'output':spec(),'pure':True}]}
    book={'device':device,'domain':'official_cycles','implementations':[],'transfers':[]}
    return graph,book


def add(graph,book,name,nodes,cost,*,inputs=None,outputs=None,baseline=False,workspace=0):
    g,s,c,_=graph_view(graph);key,i,o,contract=region_contract(g,s,c,nodes)
    row={'id':name,'device_sha256':digest(book['device']),'semantic_key':key,
         'status':'available','origin':'official_estimator','cost':cost,
         'source_sha256':'unit-source','evidence_sha256':'unit-only-not-hardware',
         'input_layouts':inputs or ['plain']*len(i),'output_layouts':outputs or ['plain']*len(o),
         'baseline':baseline,'workspace_bytes':workspace,'contract':contract}
    book['implementations'].append(row);return row


class DeviceGraph(unittest.TestCase):
    def test_locally_fast_is_globally_slow_after_boundary(self):
        g,b=fixture();add(g,b,'conv',['a'],10,baseline=True);add(g,b,'pool',['b'],10,baseline=True)
        add(g,b,'fast-conv',['a'],1,outputs=['tiled'])
        b['transfers']=[{'id':'unpack','device_sha256':digest(b['device']),
          'tensor_key':digest({'shape':[1,8],'dtype':'bfloat16'}),'from_layout':'tiled','to_layout':'plain',
          'status':'available','cost':50,'origin':'official_estimator','source_sha256':'unit-adapter',
          'evidence_sha256':'unit-only'}]
        result=plan(g,b)
        self.assertEqual(result['selected']['plan']['cost'],20)
        self.assertEqual(result['registered_space_cost_reduction'],0)
        add(g,b,'tiled-pool',['b'],2,inputs=['tiled'])
        result=plan(g,b)
        self.assertEqual(result['selected']['plan']['cost'],3)
        self.assertEqual([x['implementation'] for x in result['selected']['plan']['steps']],['fast-conv','tiled-pool'])

    def test_fusion_and_dead_pure_elimination(self):
        g,b=fixture();add(g,b,'a',['a'],10,baseline=True);add(g,b,'b',['b'],10,baseline=True)
        add(g,b,'fusion',['a','b'],5)
        g['nodes'].append({'id':'unused','operator':'unit.merge','family':'merge','inputs':['x'],'pure':True,'output':spec()})
        result=plan(g,b)
        self.assertEqual(result['selected']['plan']['cost'],5)
        self.assertEqual(result['audit']['dead_nodes_removed'],['unused'])
        self.assertTrue(result['scope_optimal'])
        self.assertFalse(result['runtime_promotion'])

    def test_devices_can_prefer_different_implementations_without_reusing_costs(self):
        g,b=fixture();add(g,b,'original',['a','b'],20,baseline=True);add(g,b,'alternate',['a','b'],5)
        other=copy.deepcopy(b);other['device']['architecture']='test-device-B'
        for row in other['implementations']:
            row['device_sha256']=digest(other['device']);row['cost']=3 if row['baseline'] else 9
        with self.assertRaises(InputError):plan(g,other)
        g2=copy.deepcopy(g);g2['device_sha256']=digest(other['device'])
        self.assertEqual(plan(g,b)['selected']['plan']['steps'][0]['implementation'],'alternate')
        self.assertEqual(plan(g2,other)['selected']['plan']['steps'][0]['implementation'],'original')

    def test_unknown_boundary_and_workspace_are_not_assumed_free(self):
        g,b=fixture();add(g,b,'fast',['a','b'],1,outputs=['tiled'])
        self.assertEqual(plan(g,b)['status'],'needs_evidence')
        row=b['implementations'][0];row['output_layouts']=['plain'];row['workspace_bytes']=None
        self.assertEqual(plan(g,b,memory_limit=10000)['status'],'needs_evidence')
        self.assertTrue(plan(g,b)['selected']['plan']['workspace_unknown'])
        row['workspace_bytes']=10000
        self.assertEqual(plan(g,b,memory_limit=100)['status'],'needs_evidence')

    def test_fanout_keeps_escaping_value_and_rejects_wrong_boundary_arity(self):
        g,b=fixture();g['nodes'].append({'id':'c','operator':'unit.add','family':'merge','inputs':['a','b'],'pure':True,'output':spec()});g['outputs']=['c']
        row=add(g,b,'ab',['a','b'],4);self.assertEqual(len(row['output_layouts']),2)
        add(g,b,'merge',['c'],2)
        self.assertEqual(plan(g,b)['selected']['plan']['cost'],6)
        row['output_layouts']=['plain']
        with self.assertRaises(InputError):plan(g,b)

    def test_ids_are_not_semantics_and_precision_is(self):
        g,b=fixture();row=add(g,b,'whole',['a','b'],5)
        other=copy.deepcopy(g);other['inputs']={'z':spec()};other['nodes'][0].update(id='u',inputs=['z']);other['nodes'][1].update(id='v',inputs=['u']);other['outputs']=['v']
        self.assertEqual(plan(other,b)['status'],'proposed')
        other['precision']['rounding']='fp32_until_output'
        self.assertEqual(plan(other,b)['status'],'needs_evidence')

    def test_mixed_domains_unproven_hardware_and_impure_graph_rejected(self):
        g,b=fixture();row=add(g,b,'all',['a','b'],5)
        row['origin']='hardware_measurement'
        with self.assertRaises(InputError):plan(g,b)
        b['domain']='hardware_ns'
        with self.assertRaises(InputError):plan(g,b)
        row.update(numerical_passed=True,npu_trace_passed=True)
        self.assertEqual(plan(g,b)['cost_unit'],'ns')
        g['nodes'][0]['pure']=False
        with self.assertRaises(InputError):plan(g,b)

    def test_family_names_do_not_hardcode_an_mlp_or_cnn_selector(self):
        for family in ('cnn','mlp','attention','pooling','merge'):
            g,b=fixture()
            for node in g['nodes']:node['family']=family
            add(g,b,'whole',['a','b'],4,baseline=True)
            self.assertEqual(plan(g,b)['family_counts'],{family:2})

    def test_budgets_do_not_claim_exhaustive_search(self):
        g,b=fixture();add(g,b,'a',['a'],10,baseline=True);add(g,b,'b',['b'],10,baseline=True)
        result=plan(g,b,max_states=1)
        self.assertFalse(result['scope_optimal']);self.assertEqual(result['status'],'needs_evidence')
        result=plan(g,b,region_limit=1)
        self.assertTrue(result['audit']['region_enumeration_truncated'])


if __name__=='__main__':unittest.main()
