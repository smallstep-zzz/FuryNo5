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
class AdmissionReceiptTests(unittest.TestCase):
    def run_until_compile(self,error):
        from tplmachine.execution_plan import export_model
        class Add(torch.nn.Module):
            def forward(self,x,y):return x+y
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'small.fxb'
            with patch('tplmachine.execution_plan._compile_groups',side_effect=error) as compiler:
                with self.assertRaises(type(error)):
                    export_model(Add().eval(),(torch.zeros(2,8,dtype=torch.bfloat16),)*2,output)
            compiler.assert_called_once()
            self.assertFalse(output.exists())
            receipt=json.loads(Path(str(output)+'.plan/preflight.json').read_text())
            self.assertEqual(receipt['status'],'admitted_not_compiled')
            self.assertEqual(receipt['compilation'],'not_run')
            self.assertEqual(receipt['npu_execution'],'not_run')
            self.assertGreaterEqual(receipt['regions'],1)
            requests=json.loads(Path(str(output)+'.plan/compile-requests.json').read_text())
            self.assertTrue(requests)
            self.assertTrue(all(set(row)=={'kind','specs','attrs','artifact_root'} for row in requests.values()))

    def test_admission_is_retained_before_compilation_starts(self):
        self.run_until_compile(RuntimeError('test boundary, compiler was not run'))

    def test_later_compiler_rejection_does_not_erase_phase_receipt(self):
        from tplmachine.edf_export import EDFExportError
        self.run_until_compile(EDFExportError('TCL_COMPILE_FAILED','test compiler rejection'))


if __name__=='__main__':unittest.main()
