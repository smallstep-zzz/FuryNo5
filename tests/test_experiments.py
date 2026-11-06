import json
from pathlib import Path
import tempfile
import unittest
from tplmachine.experiments import ExperimentStore,measurement_contract
from tplmachine.io import InputError


def semantics():
    return dict(backend='torch_runnable',compiler_version='test',measurement_scope='completed_host_call',
                unit='ns',clock_domain='host_monotonic',completion_confirmed=True,end_bound='exact',
                phase='feature',context_length=1,cache_state='stateless_warm',profiling_enabled=False,cluster=None)


class Experiments(unittest.TestCase):
    def test_automatic_fit_preserves_holdouts_and_does_not_activate(self):
        # Mock hardware labels exercise orchestration, not a hardware accuracy claim.
        fixtures=json.loads((Path(__file__).resolve().parents[1]/'examples/synthetic_measurements.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            store=ExperimentStore(Path(d)/'experiments.sqlite')
            for i,row in enumerate(fixtures):
                key=store.claim({'sdk':'test'},{'i':i})
                store.finish(key,'measured',{},measurement=semantics(),calibration=dict(row,source='hardware'))
            report=store.train_ready(Path(d)/'models')
            self.assertEqual(report['partitions'][0]['status'],'fitted')
            self.assertFalse(report['automatic_activation'])
            model=json.loads(Path(report['partitions'][0]['path']).read_text())
            self.assertFalse(set(model['partition']['train']) & set(model['partition']['test']))

    def test_claim_failure_reuse_and_scope_drift(self):
        with tempfile.TemporaryDirectory() as d:
            store=ExperimentStore(Path(d)/'experiments.sqlite')
            key=store.claim({'sdk':'a'},{'rows':16})
            self.assertIsNone(store.claim({'sdk':'a'},{'rows':16}))
            store.finish(key,'failed',{'error_type':'Unsupported'})
            self.assertIsNone(store.claim({'sdk':'a'},{'rows':16}))
            self.assertIsNotNone(store.claim({'sdk':'b'},{'rows':16}))
            self.assertIsNotNone(store.claim({'sdk':'a'},{'rows':16},retry_failed=True))
            with self.assertRaises(InputError):store.finish('unclaimed','failed',{})

    def test_training_excludes_incomplete_upper_bounds_and_missing_predictions(self):
        with tempfile.TemporaryDirectory() as d:
            store=ExperimentStore(Path(d)/'experiments.sqlite')
            for i,contract in enumerate((semantics(),dict(semantics(),end_bound='upper_bound'))):
                key=store.claim({'sdk':'a'},{'i':i})
                store.finish(key,'measured',{},measurement=contract)
            result=store.train_ready(Path(d)/'models')
            self.assertEqual(result['excluded_records'],2)
            self.assertFalse(result['automatic_activation'])
            with self.assertRaises(InputError):measurement_contract(dict(semantics(),unit='cycles'))

    def test_thirty_repetitions_cannot_trigger_training(self):
        base=json.loads((Path(__file__).resolve().parents[1]/'examples/synthetic_measurements.json').read_text())[0]
        with tempfile.TemporaryDirectory() as d:
            store=ExperimentStore(Path(d)/'experiments.sqlite')
            for i in range(30):
                key=store.claim({'sdk':'a'},{'i':i})
                store.finish(key,'measured',{},measurement=semantics(),calibration=dict(base,id=str(i),source='hardware'))
            result=store.train_ready(Path(d)/'models')
            self.assertEqual(result['partitions'][0]['independent_groups'],1)
            self.assertEqual(result['partitions'][0]['status'],'collecting')
