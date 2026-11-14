"""Embedding binding tests; mocked EDF bytes make no NPU execution claim."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
    import furiosa.tcl
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional Torch and Furiosa TCL SDK')
class EmbeddingEDF(unittest.TestCase):
    def export(self, model, ids):
        from tplmachine.tcl_edf import export_single_aten
        program = torch.export.export(model, (ids,), strict=False)

        def compile(command, **kwargs):
            Path(command[command.index('--output') + 1]).write_bytes(b'test-only-edf')
            return 0

        loader = lambda raw: SimpleNamespace(
            input_dram_shapes=['weight', 'indices'], output_dram_shapes=['output'],
            expected_num_fusion=8)
        with tempfile.TemporaryDirectory() as directory, patch(
                'subprocess.check_output', return_value=
                'tcc v2026.4.0 (runtime), furiosa-compiler 2026.4.0 (compiler)'), patch(
                'tplmachine.compile_job.run_compiler', side_effect=compile):
            return export_single_aten(program, (ids,), artifact_root=directory,
                                      edf_loader=loader).contract

    def test_index_rank_binding_and_range_contract(self):
        for shape in ((4,), (1, 4)):
            with self.subTest(shape=shape):
                model = torch.nn.Embedding(16, 8, padding_idx=0).bfloat16().eval().requires_grad_(False)
                ids = torch.tensor([0, 2, 2, 15], dtype=torch.int32).reshape(shape)
                contract = self.export(model, ids)
                self.assertEqual([x['kind'] for x in contract['inputs']],
                                 ['parameter', 'user_input'])
                self.assertEqual(contract['outputs'][0]['shape'], list(shape) + [8])
                self.assertEqual(contract['input_constraints'], [{
                    'input': contract['inputs'][1]['name'], 'kind': 'integer_range',
                    'minimum': 0, 'maximum_exclusive': 16}])
                self.assertEqual(contract['tcl_rule'], 'bf16_embedding_i32_v1')

    def test_fp32_table_preserves_output_precision(self):
        for shape in ((4,), (1, 4)):
            model = torch.nn.Embedding(16, 8).float().eval().requires_grad_(False)
            ids = torch.tensor([0, 2, 2, 15], dtype=torch.int32).reshape(shape)
            contract = self.export(model, ids)
            self.assertEqual(contract['tcl_rule'], 'fp32_embedding_i32_v1')
            self.assertEqual(contract['outputs'][0]['dtype'], 'float32')
            self.assertEqual(contract['outputs'][0]['shape'], list(shape) + [8])

    def test_int64_and_fp16_fail_before_compiler(self):
        from tplmachine.tcl_edf import export_single_aten
        for weight_dtype, index_dtype in ((torch.bfloat16, torch.int64),
                                           (torch.float16, torch.int32)):
            model = torch.nn.Embedding(16, 8).to(weight_dtype).eval().requires_grad_(False)
            ids = torch.tensor([0, 15], dtype=index_dtype)
            program = torch.export.export(model, (ids,), strict=False)
            with patch('tplmachine.compile_job.run_compiler') as compiler:
                with self.assertRaisesRegex(ValueError, 'no implicit cast'):
                    export_single_aten(program, (ids,))
                compiler.assert_not_called()

    def test_index_select_axis_zero_uses_same_contract(self):
        class IndexSelect(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('weight', torch.randn(16, 8, dtype=torch.bfloat16))

            def forward(self, ids):
                return torch.index_select(self.weight, 0, ids)

        contract = self.export(IndexSelect().eval(), torch.tensor([0, 15], dtype=torch.int32))
        self.assertEqual(contract['inputs'][0]['target'], 'weight')
        self.assertEqual(contract['outputs'][0]['shape'], [2, 8])


if __name__ == '__main__':
    unittest.main()
