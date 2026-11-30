"""Offline source-cache tests; mocked compiler/loader bytes are not NPU evidence."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tplmachine.edf_export import EDFExport, EDFExportError
from tplmachine.tcl_compiler import compile_source


class TclSourceCache(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        spec = {'shape':[2,8], 'stride':[8,1], 'dtype':'float32'}
        self.base = {'inputs':[dict(spec, name='x', kind='user_input', user_index=0),
                               dict(spec, name='w', kind='parameter', target='weight')],
                     'outputs':[dict(spec, name='y')],
                     'source_identity':{'kind':'generic-test'}, 'tcl_rule':'test-v1'}
        self.source = 'def source(x, w):\n    return x\n'
        self.raw = b'test-only-edf-bytes'
        self.loader = Mock(side_effect=lambda raw:SimpleNamespace(
            input_dram_shapes=['x ABI','w ABI'], output_dram_shapes=['y ABI'], expected_num_fusion=8))
        sdk = ModuleType('furiosa.torch');parent = ModuleType('furiosa');parent.torch = sdk
        sdk.ir = SimpleNamespace(Runnable=SimpleNamespace(from_serialized_edf=self.loader))
        sdk.set_fusion = Mock();sdk.set_mesh_kind = Mock();sdk.MeshKind = SimpleNamespace(Single=lambda:'single')
        self.stack = ExitStack();self.addCleanup(self.stack.close)
        # These tests supply a mock CLI, including mutable version responses.
        self.stack.enter_context(patch('tplmachine.compiler_identity.shutil.which', return_value=None))
        self.stack.enter_context(patch.dict(sys.modules, {'furiosa':parent,'furiosa.torch':sdk}))
        self.version = self.stack.enter_context(patch('tplmachine.tcl_compiler.version', return_value='sdk-test'))
        self.compiler_version = self.stack.enter_context(patch('tplmachine.tcl_compiler.subprocess.check_output',
            return_value='tcc 2026.4 (wrapper), furiosa-compiler 2026.4.0 (compiler-revision)'))
        def compile(command, **kwargs):
            Path(command[command.index('--output')+1]).write_bytes(self.raw)
            return 0
        self.compiler = self.stack.enter_context(patch('tplmachine.compile_job.run_compiler', side_effect=compile))

    def build(self, source=None, base=None, **kwargs):
        return compile_source(self.source if source is None else source,
            self.base if base is None else base, artifact_root=self.root, **kwargs)

    def test_exact_hit_reuses_artifact_and_verifies_public_abi_again(self):
        first = self.build();second = self.build()
        self.assertEqual(self.compiler.call_count, 1);self.assertEqual(self.loader.call_count, 2)
        self.assertFalse(first.contract['source_cache_reused']);self.assertTrue(second.contract['source_cache_reused'])
        self.assertEqual(first.contract['edf_path'], second.contract['edf_path'])
        self.assertEqual(first.edf_bytes, second.edf_bytes)
        self.assertFalse(second.contract['cache_enabled'])
        self.assertIn('--no-compiler-cache', self.compiler.call_args.args[0])
        self.assertEqual(len(list((self.root/'tcl-source-index').glob('*.json'))), 1)

    def test_every_base_field_input_order_and_exact_source_affect_identity(self):
        self.build()
        for update in ({'owner_annotation':{'precision':'fp32'}},
                       {'source_identity':{'kind':'changed'}},
                       {'inputs':list(reversed(self.base['inputs']))},
                       {'input_constraints':[{'input':'x','minimum':0}]}):
            with self.subTest(update=update):self.assertFalse(self.build(base=self.base|update).contract['source_cache_reused'])
        self.assertFalse(self.build(source=self.source+'\n').contract['source_cache_reused'])
        self.assertEqual(self.compiler.call_count, 6)

    def test_a_removed_owner_field_does_not_seed_a_different_base_contract(self):
        self.build(base=self.base|{'owner_annotation':{'precision':'fp32'}})
        self.assertFalse(self.build().contract['source_cache_reused'])
        self.assertEqual(self.compiler.call_count, 2)

    def test_sdk_full_compiler_text_and_flags_prevent_cross_identity_seeding(self):
        self.build()
        self.version.return_value = 'new-sdk'
        self.build();self.assertEqual(self.compiler.call_count, 2)
        self.compiler_version.return_value = 'tcc 2026.4 (changed-wrapper), furiosa-compiler 2026.4.0 (compiler-revision)'
        self.build();self.assertEqual(self.compiler.call_count, 3)
        with patch('tplmachine.tcl_compiler._FLAGS', ('--target-npu','renegade-8pe','--no-compiler-cache','--new-flag')):
            self.build()
        self.assertEqual(self.compiler.call_count, 4)

    def test_legacy_retained_metadata_seeds_index_without_compilation(self):
        first = self.build()
        legacy = json.loads(Path(first.contract['contract_path']).read_text())
        for key in ('compiler_version_text','compiler_command_flags','source_cache_key',
                    'source_cache_reused','source_cache_base_sha256'):
            legacy.pop(key)
        retained = EDFExport(first.edf_bytes, legacy).retain(self.root)
        shutil.rmtree(Path(first.contract['edf_path']).parent)
        shutil.rmtree(self.root/'tcl-source-index')
        second = self.build()
        self.assertTrue(second.contract['source_cache_reused'])
        self.assertEqual(second.contract['edf_path'], retained['edf_path'])
        self.assertEqual(self.compiler.call_count, 1)

    def test_selected_edf_checksum_change_fails_closed(self):
        first = self.build();Path(first.contract['edf_path']).write_bytes(b'X'*len(self.raw))
        with self.assertRaises(EDFExportError) as error:self.build()
        self.assertEqual(error.exception.code, 'TCL_SOURCE_CACHE_CORRUPT')
        self.assertEqual(self.compiler.call_count, 1);self.assertEqual(self.loader.call_count, 1)

    def test_hit_rechecks_complete_opaque_abi(self):
        self.build()
        self.loader.side_effect = lambda raw:SimpleNamespace(
            input_dram_shapes=['different ABI','w ABI'],output_dram_shapes=['y ABI'],expected_num_fusion=8)
        with self.assertRaises(EDFExportError) as error:self.build()
        self.assertEqual(error.exception.code, 'ABI_METADATA_MISMATCH')
        self.assertEqual(self.compiler.call_count, 1)

    def test_missing_artifact_files_are_recompiled_and_restored(self):
        first = self.build();Path(first.contract['edf_path']).unlink()
        second = self.build()
        self.assertFalse(second.contract['source_cache_reused']);self.assertEqual(self.compiler.call_count, 2)
        self.assertEqual(Path(second.contract['edf_path']).read_bytes(), self.raw)
        Path(second.contract['contract_path']).unlink()
        third = self.build()
        self.assertFalse(third.contract['source_cache_reused']);self.assertEqual(self.compiler.call_count, 3)
        self.assertTrue(self.build().contract['source_cache_reused'])

    def test_custom_loader_or_abi_reader_bypasses_lookup_and_publication(self):
        physical = {direction:[{k:s[k] for k in ('shape','dtype','stride')} for s in self.base[direction]]
                    for direction in ('inputs','outputs')}
        for _ in range(2):
            result = self.build(edf_loader=self.loader)
            self.assertFalse(result.contract['source_cache_reused'])
        for _ in range(2):self.build(abi_reader=lambda runnable:physical)
        self.assertEqual(self.compiler.call_count, 4)
        self.assertFalse((self.root/'tcl-source-index').exists())

    def test_compilation_failure_is_not_published(self):
        self.compiler.side_effect = lambda *args,**kwargs:1
        for _ in range(2):
            with self.assertRaises(EDFExportError) as error:self.build()
            self.assertEqual(error.exception.code, 'TCL_COMPILE_FAILED')
        self.assertEqual(self.compiler.call_count, 2)
        self.assertFalse(list((self.root/'tcl-source-index').glob('*.json')))

    def test_seed_lookup_is_bounded_by_records_and_total_metadata_bytes(self):
        self.build();shutil.rmtree(self.root/'tcl-source-index')
        with patch('tplmachine.tcl_compiler._MAX_SEED_RECORDS', 0):self.build()
        self.assertEqual(self.compiler.call_count, 2)
        shutil.rmtree(self.root/'tcl-source-index')
        with patch('tplmachine.tcl_compiler._MAX_METADATA', 1):self.build()
        self.assertEqual(self.compiler.call_count, 3)

    def test_concurrent_identical_requests_compile_once(self):
        entered = threading.Event();release = threading.Event()
        compile = self.compiler.side_effect
        def paused(command, **kwargs):
            entered.set()
            if not release.wait(5):raise AssertionError('test compiler was not released')
            return compile(command, **kwargs)
        self.compiler.side_effect = paused
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.build);self.assertTrue(entered.wait(5))
            second = pool.submit(self.build);release.set()
            rows = [first.result(),second.result()]
        self.assertEqual(self.compiler.call_count, 1)
        self.assertEqual(sorted(r.contract['source_cache_reused'] for r in rows), [False,True])


if __name__=='__main__':unittest.main()
