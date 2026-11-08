import contextlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from tplmachine.io import write_json
from optimization_playground.tests.test_egraph import contract
from optimization_playground.official_mlp_estimates import run


class OfficialMlpEstimates(unittest.TestCase):
    def test_estimates_cannot_claim_execution_accuracy_or_wall_speedup(self):
        for available in (True,False):
            with self.subTest(available=available),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);retained=root/'retained'
                write_json(retained/'prepared/one/prepare.json',{'workload':{
                    'contract':contract(),'fixture_sha256':'fixed','model':'fixture'}})
                tcl=types.ModuleType('furiosa.tcl')
                tcl.specialize_kernel=lambda kernel,shape:types.SimpleNamespace(dsl='test '+kernel)
                furiosa=types.ModuleType('furiosa');furiosa.tcl=tcl
                kernels=types.ModuleType('optimization_playground.official_mlp_kernels')
                kernels.baseline='baseline';kernels.packed='packed'
                settings=types.ModuleType('fxbex.settings');settings.npu_lock=contextlib.nullcontext
                fxbex=types.ModuleType('fxbex');fxbex.settings=settings
                provider=types.SimpleNamespace(tool={'test':True},evaluate=lambda path,**kwargs:{
                    'value_origin':'official_estimator' if available else 'unknown',
                    'estimated_cycles':(100 if path.stem=='baseline' else 70) if available else None})
                modules={'furiosa':furiosa,'furiosa.tcl':tcl,
                         'optimization_playground.official_mlp_kernels':kernels,
                         'fxbex':fxbex,'fxbex.settings':settings}
                with patch.dict(sys.modules,modules),patch('tplmachine.cost_provider.CostEstimator',return_value=provider):
                    result=run(retained,root/'report',root/'cache')
                self.assertEqual(result['npu_calls'],0)
                self.assertFalse(result['hardware_measured'])
                self.assertFalse(result['numerical_validated'])
                self.assertFalse(result['runtime_promotion'])
                self.assertEqual(result['unit'],'cycles')
                if available:self.assertAlmostEqual(result['estimated_packed_cycle_reduction'],.3)
                else:self.assertNotIn('estimated_packed_cycle_reduction',result)
                self.assertEqual(result['status'],'estimated' if available else 'partial_or_failed')


if __name__=='__main__':unittest.main()
