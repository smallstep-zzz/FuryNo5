from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import pickle
import tempfile
import unittest

try:
    import torch
except ImportError:
    torch = None

from tplmachine.edf_export import EDFExportError, bind_exported, export_edf


class EDFExportErrorTests(unittest.TestCase):
    def test_compiler_error_survives_worker_serialization(self):
        original = EDFExportError('TCL_COMPILE_FAILED', 'invalid elementwise layout')
        restored = pickle.loads(pickle.dumps(original))
        self.assertEqual(restored.code, original.code)
        self.assertEqual(str(restored), str(original))


@unittest.skipIf(torch is None, 'optional PyTorch not installed')
class EDFExportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        env = patch.dict('os.environ', {'TCLMACHINE_ARTIFACT_ROOT': directory.name})
        env.start()
        self.addCleanup(env.stop)

    def fixture(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(3, 4), requires_grad=False)
                self.register_buffer('bias', torch.randn(3))
            def forward(self, x):
                return torch.nn.functional.linear(x, self.weight, self.bias)
        model, args = Model(), (torch.randn(2, 4),)
        return torch.export.export(model, args, strict=False), args

    def bridges(self, inputs=3, outputs=1, graphs=1, is_edf=True):
        graph = SimpleNamespace(is_edf=lambda: is_edf, serialize=lambda: b'genuine-compiler-bytes')
        compiler = Mock(return_value=SimpleNamespace(graphs=[graph] * graphs, graph_metadata='actual-sdk-metadata'))
        loader = Mock(return_value=SimpleNamespace(input_dram_shapes=[f'input{i}:opaque' for i in range(inputs)],
                                                  output_dram_shapes=[f'output{i}:opaque' for i in range(outputs)]))
        return compiler, loader

    def test_ordered_lifted_bindings_and_no_graph_execution(self):
        exported, args = self.fixture()
        plan = bind_exported(exported, args)
        self.assertEqual([s['kind'] for s in plan.contract['inputs']], ['parameter', 'buffer', 'user_input'])
        self.assertEqual(plan.contract['inputs'][0]['target'], 'weight')
        self.assertEqual(plan.contract['inputs'][1]['target'], 'bias')
        self.assertIs(plan.runtime_args[0], exported.state_dict['weight'])
        self.assertIs(plan.runtime_args[2], args[0])
        self.assertFalse(plan.contract['source_identity']['checkpoint_values_embedded'])
        self.assertTrue(any(x.endswith('.Model') for x in plan.contract['source_identity']['captured_model_classes']))
        json.dumps(plan.contract)

    def test_official_compile_contract_and_exclusive_write(self):
        exported, args = self.fixture()
        compiler, loader = self.bridges()
        loader.return_value.expected_num_fusion = 8
        config = {'implicit_type_casting': False}
        result = export_edf(exported, args, compiler=compiler, edf_loader=loader, config=config)
        self.assertIs(compiler.call_args.args[0], exported.graph_module)
        self.assertIs(compiler.call_args.args[1][0], exported.state_dict['weight'])
        self.assertEqual(compiler.call_args.kwargs['target_ir'], 'edf')
        self.assertFalse(compiler.call_args.kwargs['enable_cache'])
        self.assertEqual(result.contract['graph_metadata'], 'actual-sdk-metadata')
        self.assertEqual(result.contract['compiler_config'], config)
        self.assertEqual(result.contract['expected_num_fusion'], 8)
        self.assertEqual(result.contract['validation']['external_weight_variation'], 'not_tested')
        self.assertEqual(result.contract['abi']['logical_to_physical_metadata'], 'unknown')
        self.assertTrue(result.contract['abi']['arity_verified'])
        self.assertFalse(result.contract['runtime_device_loaded'])
        self.assertEqual(result.contract['npu_execution'], 'not_run')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.edf'
            report = result.write(path)
            self.assertEqual(path.read_bytes(), b'genuine-compiler-bytes')
            self.assertEqual(report['edf_path'], str(path.resolve()))
            json.dumps(report)
            with self.assertRaises(FileExistsError):
                result.write(path)

    def test_compilation_retains_edf_without_caller_write(self):
        exported, args = self.fixture()
        compiler, loader = self.bridges()
        result = export_edf(exported, args, compiler=compiler, edf_loader=loader)
        self.assertEqual(result.contract['artifact_owner'], 'TCLMachine')
        path = Path(result.contract['edf_path'])
        self.assertEqual(path.read_bytes(), result.edf_bytes)
        contract = json.loads(Path(result.contract['contract_path']).read_text())
        self.assertEqual(contract['edf_sha256'], result.contract['edf_sha256'])
        again = export_edf(exported, args, compiler=compiler, edf_loader=loader)
        self.assertEqual(again.contract['edf_path'], str(path))
        path.write_bytes(b'corrupt')
        with self.assertRaises(EDFExportError) as caught:
            export_edf(exported, args, compiler=compiler, edf_loader=loader)
        self.assertEqual(caught.exception.code, 'ARTIFACT_CONFLICT')

    def test_nonpersistent_buffer_uses_exported_constants_without_guessing(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('positions', torch.ones(2, 4), persistent=False)
            def forward(self, x):
                return x + self.positions
        args = (torch.randn(2, 4),)
        exported = torch.export.export(Model(), args, strict=False)
        plan = bind_exported(exported, args)
        self.assertIs(plan.runtime_args[0], exported.constants['positions'])
        self.assertEqual(plan.contract['inputs'][0]['kind'], 'buffer')
        exported.constants.clear()
        with self.assertRaises(EDFExportError) as caught:
            bind_exported(exported, args)
        self.assertEqual(caught.exception.code, 'STATE_BINDING_MISSING')

    def test_multigraph_non_edf_and_abi_arity_are_not_guessed(self):
        exported, args = self.fixture()
        for options, code in [({'graphs': 2}, 'SINGLE_EDF_REQUIRED'),
                              ({'graphs': 0}, 'SINGLE_EDF_REQUIRED'),
                              ({'is_edf': False}, 'NON_EDF_GRAPH'),
                              ({'inputs': 2}, 'ABI_ARITY_MISMATCH'),
                              ({'outputs': 2}, 'ABI_ARITY_MISMATCH')]:
            with self.subTest(options=options):
                compiler, loader = self.bridges(**options)
                with self.assertRaises(EDFExportError) as caught:
                    export_edf(exported, args, compiler=compiler, edf_loader=loader)
                self.assertEqual(caught.exception.code, code)

    def test_explicit_abi_reader_must_match_all_metadata(self):
        exported, args = self.fixture()
        plan = bind_exported(exported, args).contract
        abi = {key: [{field: value[field] for field in ('shape', 'dtype', 'stride')} for value in plan[key]]
               for key in ('inputs', 'outputs')}
        compiler, loader = self.bridges()
        result = export_edf(exported, args, compiler=compiler, edf_loader=loader,
                            abi_reader=lambda _: abi)
        self.assertEqual(result.contract['abi']['logical_to_physical_metadata'], 'verified_by_explicit_reader')
        abi['inputs'][0]['dtype'] = 'bfloat16'
        with self.assertRaises(EDFExportError) as caught:
            export_edf(exported, args, compiler=compiler, edf_loader=loader, abi_reader=lambda _: abi)
        self.assertEqual(caught.exception.code, 'ABI_METADATA_MISMATCH')

    def test_metadata_mismatch_and_noncontiguous_inputs_stop_before_compile(self):
        exported, args = self.fixture()
        for bad in ((torch.randn(3, 4),), (torch.randn(4, 2).T,)):
            compiler, loader = self.bridges()
            with self.assertRaises(EDFExportError):
                export_edf(exported, bad, compiler=compiler, edf_loader=loader)
            compiler.assert_not_called()

    def test_non_json_compiler_config_rejected_before_compilation(self):
        exported, args = self.fixture()
        for config in ({'value': float('nan')}, {'shape': (2, 3)}, {1: True}):
            compiler, loader = self.bridges()
            with self.assertRaises(EDFExportError) as caught:
                export_edf(exported, args, config=config, compiler=compiler, edf_loader=loader)
            self.assertEqual(caught.exception.code, 'CONFIG_UNSERIALIZABLE')
            compiler.assert_not_called()

    def test_constants_python_arguments_and_mutation_need_explicit_adapters(self):
        class Constant(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.ones(2, 4)
            def forward(self, x):
                return x + self.value
        class Mutation(torch.nn.Module):
            def forward(self, x):
                return x.add_(1)
        args = (torch.randn(2, 4),)
        for model in (Constant(), Mutation()):
            exported = torch.export.export(model, args, strict=False)
            with self.assertRaises(EDFExportError):
                bind_exported(exported, args)
        exported, _ = self.fixture()
        with self.assertRaises(EDFExportError) as caught:
            bind_exported(exported, (True,))
        self.assertEqual(caught.exception.code, 'FLAT_INPUTS_REQUIRED')


if __name__ == '__main__':
    unittest.main()
