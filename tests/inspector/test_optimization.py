from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from test_inspector import fixture
from tplmachine.inspector.catalog import Catalog, context_text
from tplmachine.inspector.context import compact, detail
from tplmachine.inspector.optimization import read_optimization, write_optimization
from tplmachine.inspector.mapping import digest


class OptimizationReceiptTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.package,_=fixture(self.root);artifact=sha256(self.package.read_bytes()).hexdigest()
        baseline='a'*64
        self.record={'schema':'fha.inspector-optimization.v1','source':'FHA',
            'artifact_sha256':artifact,'baseline_sha256':baseline,
            'verification':{'artifact':artifact,'baseline_artifact':baseline,'status':'passed',
                'numerical_pass':True,'unknown_graphs':0,'cpu_model_ops':0,'compiler_calls':0,
                'expected_graphs':2,'confirmed_graphs':2,'npu_tasks':4,'trace_sha256':'e'*64,
                'fixtures':[{'output_equal':True,'pixels_equal':True}]},
            'review':{'candidate':{'artifact':artifact,'verified':True},'baseline':{'artifact':baseline,'verified':True},
                'decision':'prefer_candidate','selected':{'artifact':artifact}},
            'summary':{'candidate_sha256':artifact,'baseline_sha256':baseline}}
        self.path=Path(str(self.package)+'.optimization.json')

    def tearDown(self):
        self.tmp.cleanup()

    def write(self,record=None):
        self.path.write_text(json.dumps(record or self.record))

    def test_receipt_is_bound_and_available_as_small_context_then_explicit_detail(self):
        self.write();catalog=Catalog([self.root]);model=catalog.inspect(next(iter(catalog.paths)))
        self.assertEqual(model['optimization']['status'],'matched')
        full=context_text(model,'model','forward','0')
        snapshot=compact(full,model)
        self.assertEqual(snapshot['optimization']['npu_graphs'],2)
        self.assertNotIn('record',snapshot['optimization'])
        self.assertEqual(detail(full,model,'optimization')['record'],self.record)
        self.assertLessEqual(len(json.dumps(snapshot).encode()),1400)
        self.assertNotIn('measurement',snapshot)

    def test_changed_package_or_failed_verification_is_not_admitted(self):
        self.write();original=self.package.read_bytes();self.package.write_bytes(original+b'changed')
        self.assertEqual(read_optimization(self.package)['status'],'invalid')
        self.package.write_bytes(original)
        for key,value in (('confirmed_graphs',1),('numerical_pass',False),('unknown_graphs',1),
                          ('cpu_model_ops',False),('trace_sha256',None)):
            record=deepcopy(self.record);record['verification'][key]=value;self.write(record)
            self.assertEqual(read_optimization(self.package)['status'],'invalid')

    def test_fixed_reference_mode_binds_the_same_contract_without_claiming_bitwise_outputs(self):
        record=deepcopy(self.record)
        contract={'reference':'independent CPU FP32','source_sha256':'d'*64,
            'policy':'unchanged pre-existing baseline gates','outputs':{'output':{'atol':1e-4,'rtol':1e-4}}}
        gate=digest(contract)
        record['verification'].update(numerical_mode='fixed_reference_gates',numerical_contract=contract,
            fixtures=[{'reference_passed':True,'gate_sha256':gate,'input_sha256':'1'*64,
                'reference_sha256':'2'*64,'candidate_output_sha256':'3'*64,
                'output_equal':False,'pixels_equal':False}])
        record['summary']['numerical_contract']=deepcopy(contract)
        record['review']['profile']={'numerical_contract_sha256':gate}
        self.write(record)
        self.assertEqual(read_optimization(self.package)['status'],'matched')
        for mutate in (
                lambda r:r['verification']['numerical_contract']['outputs']['output'].update(atol=1),
                lambda r:r['verification']['fixtures'][0].update(reference_passed=False),
                lambda r:r['verification']['fixtures'][0].update(gate_sha256='0'*64),
                lambda r:r['verification'].update(numerical_mode='unknown')):
            bad=deepcopy(record);mutate(bad);self.write(bad)
            self.assertEqual(read_optimization(self.package)['status'],'invalid')

    def test_compiler_scope_labels_require_both_the_receipt_and_exact_request_key(self):
        key='b'*64
        with zipfile.ZipFile(self.package,'w') as archive:
            archive.writestr('manifest.json','{}')
            archive.writestr('execution_plan.json',json.dumps({'format':'sdk-runnable','steps':[
                {'key':key,'path':'edfs/test.runnable','sha256':'e'*64,'args':{'nodes':[]}}]}))
        artifact=sha256(self.package.read_bytes()).hexdigest();record=deepcopy(self.record)
        record['artifact_sha256']=record['verification']['artifact']=artifact
        record['review']['candidate']['artifact']=record['review']['selected']['artifact']=artifact
        record['summary'].update(candidate_sha256=artifact,compiler_regions=[{'request_key':key,'scope':'branched block'}])
        def scope():
            catalog=Catalog([self.root]);model=catalog.inspect(next(iter(catalog.paths)))
            return model['components'][0]['entries']['compile requests']['steps'][0]['scope']
        self.write(record);self.assertEqual(scope(),'branched block')
        record['summary']['compiler_regions'][0]['request_key']='c'*64
        self.write(record);self.assertEqual(scope(),'')
        record['summary']['compiler_regions'][0]['request_key']=key
        record['verification']['numerical_pass']=False
        self.write(record);self.assertEqual(scope(),'')

    def test_relative_l2_contract_stays_bound_and_rejects_invalid_limits(self):
        record=deepcopy(self.record)
        contract={'reference':'frozen CPU logits','source_sha256':'d'*64,
            'policy':'unchanged pre-existing baseline gates','outputs':{'logits':{'relative_l2':.02}}}
        gate=digest(contract)
        record['verification'].update(numerical_mode='fixed_reference_gates',numerical_contract=contract,
            fixtures=[{'reference_passed':True,'gate_sha256':gate,'input_sha256':'1'*64,
                'reference_sha256':'2'*64,'candidate_output_sha256':'3'*64}])
        record['summary']['numerical_contract']=deepcopy(contract)
        record['review']['profile']={'numerical_contract_sha256':gate}
        self.write(record);self.assertEqual(read_optimization(self.package)['status'],'matched')
        for value in (-.01,True,float('inf')):
            bad=deepcopy(record);bad['verification']['numerical_contract']['outputs']['logits']['relative_l2']=value
            self.write(bad);self.assertEqual(read_optimization(self.package)['status'],'invalid')

    def test_sidecar_change_invalidates_metadata_cache_and_contradicting_selection_is_rejected(self):
        catalog=Catalog([self.root]);model_id=next(iter(catalog.paths))
        self.assertNotIn('optimization',catalog.inspect(model_id))
        self.write();self.assertEqual(catalog.inspect(model_id)['optimization']['status'],'matched')
        changed=deepcopy(self.record);changed['review']['selected']['artifact']='f'*64
        self.write(changed)
        self.assertEqual(catalog.inspect(model_id)['optimization']['status'],'invalid')
        changed=deepcopy(self.record);changed['review']['candidate']['verified']=False
        self.write(changed)
        self.assertEqual(catalog.inspect(model_id)['optimization']['status'],'invalid')

    def test_symlink_and_oversized_records_are_not_read(self):
        other=self.root/'other.json';other.write_text(json.dumps(self.record))
        self.path.symlink_to(other)
        self.assertEqual(read_optimization(self.package)['status'],'invalid')
        self.path.unlink();self.path.write_text(' '*32769)
        self.assertEqual(read_optimization(self.package)['status'],'invalid')

    def test_writer_validates_before_attach_and_never_replaces_an_existing_receipt(self):
        invalid=deepcopy(self.record);invalid['verification']['numerical_pass']=False
        with self.assertRaises(ValueError):write_optimization(self.package,invalid)
        self.assertFalse(self.path.exists())
        result=write_optimization(self.package,self.record)
        self.assertEqual(result['status'],'matched')
        original=self.path.read_bytes()
        with self.assertRaises(FileExistsError):write_optimization(self.package,self.record)
        self.assertEqual(self.path.read_bytes(),original)
