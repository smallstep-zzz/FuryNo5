import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'optional PyTorch')
class ExpCaptureTests(unittest.TestCase):
    def model(self):
        class Exp(torch.nn.Module):
            def forward(self,x):return x.exp()
        return Exp().eval()

    def test_bf16_preflight_admits_without_compiler_or_device(self):
        from tplmachine.execution_plan import export_model
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'exp.fxb'
            with patch('tplmachine.execution_plan._compile_groups',side_effect=AssertionError('must not compile')):
                result=export_model(self.model(),(torch.ones(16,dtype=torch.bfloat16),),output,preflight_only=True)
            self.assertEqual(result['status'],'admitted_not_compiled')
            self.assertEqual(result['regions'],1)
            inventory=json.loads(Path(str(output)+'.plan/operator-inventory.json').read_text())
            exp=next(row for row in inventory['nodes'] if row['operator']=='aten.exp.default')
            self.assertEqual(exp['family'],'exp_family')
            self.assertEqual(exp['admission'],'metadata_admitted')
            self.assertEqual(exp['npu_execution'],'unknown')

    def test_fp32_metadata_admits_qualified_shape_without_compiling(self):
        from tplmachine.execution_plan import export_model
        with tempfile.TemporaryDirectory() as directory:
            with patch('tplmachine.execution_plan._compile_groups',side_effect=AssertionError('must not compile')):
                result=export_model(self.model(),(torch.ones(1,16,64),),
                                    Path(directory)/'exp.fxb',preflight_only=True)
            self.assertEqual(result['status'],'admitted_not_compiled')
            self.assertEqual(result['regions'],1)

    def test_tiny_unqualified_fp32_exp_remains_a_blocker(self):
        from tplmachine.execution_plan import export_model
        from tplmachine.edf_export import EDFExportError
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'exp.fxb'
            with patch('tplmachine.execution_plan._compile_groups',side_effect=AssertionError('must not compile')):
                with self.assertRaises(EDFExportError):
                    export_model(self.model(),(torch.ones(16),),output,preflight_only=True)
            summary=json.loads(Path(str(output)+'.plan/preflight.json').read_text())
            self.assertEqual(summary['counts'],{'aten.exp.default':1})
            self.assertIn('memory explosion',summary['first_failures'][0]['reason'])

    def test_exp_tensor_metadata_does_not_replace_source_architecture(self):
        from tplmachine.execution_plan import export_model
        from tests.test_execution_plan import Producer
        source={'architecture':'ExpFixture','scope':'small numerical fixture'}
        with tempfile.TemporaryDirectory() as directory, \
                patch('tplmachine.execution_plan._compile_kernel',side_effect=Producer().compile), \
                patch('fxbex.execution_fxb.export_execution_plan',return_value={}) as writer:
            export_model(self.model(),(torch.ones(16,dtype=torch.bfloat16),),
                         Path(directory)/'exp.fxb',source_metadata=source,compile_workers=1)
            self.assertEqual(writer.call_args.args[0]['source_metadata'],source)


if __name__=='__main__':unittest.main()
