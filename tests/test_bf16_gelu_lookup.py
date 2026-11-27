import sys
import json
import tempfile
from pathlib import Path
import types
import unittest
from unittest.mock import patch

from tplmachine.research.bf16_gelu_lookup import (
    bf16_gelu_oracle, compile_bf16_gelu_lookup, load_bf16_gelu_lookup,
    npu_validation_argv, _persist_validation_failure,
)


class LookupContractTests(unittest.TestCase):
    def test_invalid_modes_before_sdk_import(self):
        for mode in ('exact', '', None, True):
            with self.subTest(mode=mode):
                for call in (lambda: bf16_gelu_oracle(mode),
                             lambda: compile_bf16_gelu_lookup(32, artifact_root='unused', approximate=mode),
                             lambda: load_bf16_gelu_lookup({'gelu_lookup': {'approximate': mode}}),
                             lambda: npu_validation_argv('unused', approximate=mode)):
                    with self.assertRaises(ValueError):
                        call()

    def test_invalid_encoding_before_sdk_import(self):
        for encoding in ('int32', None, ''):
            for call in (lambda: compile_bf16_gelu_lookup(32, artifact_root='unused', input_encoding=encoding),
                         lambda: npu_validation_argv('unused', input_encoding=encoding),
                         lambda: load_bf16_gelu_lookup({'gelu_lookup': {'input_encoding': encoding}})):
                with self.assertRaises(ValueError):
                    call()
        with self.assertRaisesRegex(ValueError, 'even'):
            compile_bf16_gelu_lookup(33, artifact_root='unused', input_encoding='packed_i32')

    def test_invalid_sizes_before_sdk_import(self):
        for size in (31, 262145, True, 32.0):
            with self.assertRaises(ValueError):
                compile_bf16_gelu_lookup(size, artifact_root='unused')

    def test_mode_is_in_contract_and_cache_identity(self):
        tcl = types.ModuleType('furiosa.tcl')
        tcl.tensor_operation = tcl.kernel = lambda f: f
        tcl.specialize_kernel = lambda *a: types.SimpleNamespace(dsl='same gather source')
        compiler = types.ModuleType('tplmachine.tcl_compiler')
        compiler.compile_source = lambda source, contract, **kw: types.SimpleNamespace(contract=contract)
        furiosa = types.ModuleType('furiosa')
        furiosa.tcl = tcl
        with patch.dict(sys.modules, {'furiosa': furiosa, 'furiosa.tcl': tcl,
                                      'tplmachine.tcl_compiler': compiler}):
            exact = compile_bf16_gelu_lookup(32, artifact_root='unused')
            tanh = compile_bf16_gelu_lookup(262144, artifact_root='unused', approximate='tanh')
            packed = compile_bf16_gelu_lookup(262144, artifact_root='unused', approximate='tanh',
                                             input_encoding='packed_i32')
        self.assertEqual(exact['gelu_lookup']['approximate'], 'none')
        self.assertEqual(tanh['gelu_lookup']['approximate'], 'tanh')
        self.assertNotEqual(exact['source_identity'], tanh['source_identity'])
        self.assertEqual(tanh['gelu_lookup']['input_encoding'], 'bf16')
        self.assertEqual(packed['gelu_lookup']['elements'], 262144)
        self.assertEqual(packed['gelu_lookup']['input_encoding'], 'packed_i32')
        self.assertNotEqual(tanh['source_identity'], packed['source_identity'])
        self.assertEqual(packed['inputs'][0]['dtype'], 'int32')
        self.assertEqual(packed['inputs'][0]['shape'], [131072])
        self.assertEqual(packed['outputs'][0]['dtype'], 'bfloat16')
        self.assertEqual(packed['outputs'][0]['shape'], [262144])

    def test_failure_report_written_before_raise(self):
        report = {'mismatch_count': 252, 'first_mismatch': {'input_bits': 2},
                  'nonfinite_mismatch_count': 0, 'signed_zero_mismatch_count': 0,
                  'trace': 'trace-65536.json'}
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(RuntimeError, 'validation.json'):
                _persist_validation_failure(root, [report])
            self.assertEqual(json.loads((Path(root) / 'validation.json').read_text()), [report])

    def test_bounded_validation_argv(self):
        argv = npu_validation_argv('/tmp/gelu research', approximate='tanh')
        self.assertEqual(argv[:2], ['python', '-m'])
        self.assertNotIn('timeout', argv)
        self.assertEqual(argv[argv.index('--approximate') + 1], 'tanh')
        self.assertEqual(argv[-2:], ['--input-encoding', 'bf16'])
        self.assertEqual(npu_validation_argv('unused', input_encoding='packed_i32')[-1], 'packed_i32')
        self.assertIn('/tmp/gelu research', argv)
        self.assertIn('--validate-npu', argv)


class LookupCodegenTests(unittest.TestCase):
    def test_installed_public_tcl_specializes_both_encodings(self):
        try:
            import furiosa.tcl
        except ImportError:
            self.skipTest('Public TCL SDK not installed')
        from types import SimpleNamespace
        with patch('tplmachine.tcl_compiler.compile_source',
                   lambda source, contract, **kwargs: SimpleNamespace(contract=dict(contract, source=source))):
            for encoding in ('bf16','packed_i32'):
                with self.subTest(encoding=encoding):
                    contract=compile_bf16_gelu_lookup(65536,artifact_root='unused',approximate='tanh',input_encoding=encoding)
                    self.assertTrue(contract['source'])
                    self.assertEqual(contract['inputs'][0]['dtype'],'int32' if encoding=='packed_i32' else 'bfloat16')


class LookupOracleTests(unittest.TestCase):
    def test_every_bf16_pattern_matches_original_cpu_bits(self):
        import torch
        torch.set_num_threads(2)
        inputs = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
        for mode in ('none', 'tanh'):
            with self.subTest(mode=mode):
                expected = torch.nn.functional.gelu(inputs, approximate=mode)
                actual = bf16_gelu_oracle(mode)
                self.assertEqual(actual.device.type, 'cpu')
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
        self.assertTrue(torch.equal(bf16_gelu_oracle().view(torch.int16),
                                    bf16_gelu_oracle('none').view(torch.int16)))
        self.assertFalse(torch.equal(bf16_gelu_oracle('none').view(torch.int16),
                                     bf16_gelu_oracle('tanh').view(torch.int16)))


if __name__ == '__main__':
    unittest.main()
