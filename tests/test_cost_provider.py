import math
from pathlib import Path
import tempfile
import unittest

from tplmachine.cost_provider import CostEstimator
from tplmachine.io import digest,file_digest,write_json


class CostProviderTests(unittest.TestCase):
    def make(self,root,evaluator,predict=None):
        tool={'available':True,'evaluate_tcl':True,'version':'test'}
        registry=root/'registry';registry.mkdir();model=registry/'model.ubj';model.write_bytes(b'test-only serialization')
        metadata={'target':'compiler_estimated_cycles','status':'proposal_better_than_constant',
                  'scope_sha256':digest({'tool':tool,'target':'renegade-8pe'}),'model_sha256':file_digest(model),
                  'validation_mean_abs_log_error':.2}
        write_json(registry/'latest.json',{'improvement_only':True,'runtime_eligible':False,'model':str(model),
            'metadata':metadata,'version':'v1'})
        return CostEstimator(root/'data',tool=tool,prior_registry=registry,evaluator=evaluator,predict_log=predict)

    def test_official_value_is_forwarded_unchanged_without_predictor(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'a.tc';source.write_text('test')
            provider=self.make(root,lambda *a,**k:{'status':'estimated','source_kind':'compiler_estimate','estimated_cycles':123},
                               lambda *a:(_ for _ in ()).throw(AssertionError('predictor used')))
            result=provider.evaluate(source,shape=[1,128,128])
            self.assertEqual(result['estimated_cycles'],123)
            self.assertEqual(result['value_origin'],'official_estimator')
            self.assertFalse(result['learned_predictor_used'])

    def test_failed_official_value_uses_tagged_compatible_prediction_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'a.tc';source.write_text('unsupported test')
            provider=self.make(root,lambda *a,**k:{'status':'failed','message':'no tactic'},lambda *a:math.log(456))
            result=provider.evaluate(source,shape=[1,128,128])
            self.assertAlmostEqual(result['estimated_cycles'],456)
            self.assertEqual(result['value_origin'],'learned_surrogate')
            self.assertEqual(result['model_version'],'v1')
            self.assertFalse(result['hardware_measured'])
            self.assertIsNone(provider.evaluate(source,shape=[1,128,128],dtype='float32')['estimated_cycles'])
            from tplmachine.improvement import Workspace
            work=Workspace(root/'data')
            try:
                row=work.store.get(digest({'tcl_sha256':file_digest(source),'tool':provider.tool,'target':provider.target}))
                self.assertEqual(row['status'],'failed')
                self.assertIsNone(row.get('estimated_cycles')) # prediction never becomes a teacher label
            finally:work.close()

    def test_missing_or_mismatched_prior_returns_unknown(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);provider=self.make(root,lambda *a,**k:{'status':'failed'})
            provider.tool['version']='different-compiler'
            result=provider.from_observation({'status':'failed'},shape=[1,128,128])
            self.assertIsNone(result['estimated_cycles'])
            self.assertEqual(result['value_origin'],'unknown')

    def test_invalid_official_value_and_corrupt_prior_are_not_returned(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);provider=self.make(root,lambda *a,**k:{},lambda *a:math.log(7))
            for value in (None,0,-1,float('nan'),float('inf'),True):
                row={'status':'estimated','source_kind':'compiler_estimate','estimated_cycles':value}
                result=provider.from_observation(row,shape=[1,128,128])
                self.assertEqual(result['value_origin'],'learned_surrogate')
            (root/'registry/model.ubj').write_bytes(b'changed')
            result=provider.from_observation({'status':'failed'},shape=[1,128,128])
            self.assertEqual(result['value_origin'],'unknown')
            self.assertIn('hash mismatch',result['fallback_unavailable'])


if __name__=='__main__':unittest.main()
