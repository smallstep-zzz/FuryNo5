from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from test_inspector import fixture
from tplmachine.inspector.catalog import Catalog, context_text
from tplmachine.inspector.context import compact, detail
from tplmachine.inspector.optimization import read_optimization, write_optimization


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
