from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import patch
import json
from pathlib import Path
import tempfile
import threading

from tplmachine.execution_plan import _compile_groups, _compile_group
from tplmachine.edf_export import EDFExportError


def group(key):
    return {'key': key, 'kind': 'relu', 'specs': [key]}


class CompileDispatchTests(TestCase):
    def test_ordered_norm_dispatch_preserves_epsilon(self):
        group = {'key': 'norm', 'kind': 'ordered_norm',
                 'specs': [{'shape': [32, 128]}], 'ordered_norm': {'epsilon': 1e-6}}
        with patch('tplmachine.execution_plan._compile_group', return_value={}) as compile:
            _compile_groups([group], '/tmp/a', 1)
        self.assertEqual(compile.call_args.args[0][-1], {'epsilon': 1e-6})
        fragment = {'compatibility': {}, 'compiler_identity': {}}
        with patch('tplmachine.research.ordered_layer_norm_plan.build_ordered_layer_norm_plan') as build, \
             patch('tplmachine.research.ordered_layer_norm_plan.compile_ordered_layer_norm_plan', return_value=fragment):
            _compile_group(('ordered_norm', group['specs'], '/tmp/a', {'epsilon': 1e-6}))
        build.assert_called_once_with([32, 128], eps=1e-6)

    def test_completion_order_does_not_change_recipe_bindings(self):
        with patch('concurrent.futures.ProcessPoolExecutor', side_effect=lambda **kw: ThreadPoolExecutor(kw['max_workers'])), \
             patch('tplmachine.execution_plan._compile_group', side_effect=lambda r: {'tag':r[1][0]}):
            keys, records = _compile_groups([group('b'), group('a'), group('b')], '/tmp/a', 2)
        self.assertEqual(list(keys), ['b', 'a'])
        self.assertEqual(records, [{'tag':'b'}, {'tag':'a'}])

    def test_failure_journal_keeps_completed_sibling_and_unstarted_work(self):
        entered=threading.Event()
        def compile(request):
            key=request[1][0]
            if key=='bad':
                entered.set()
                raise EDFExportError('TCL_COMPILE_FAILED','isolated rejection')
            self.assertTrue(entered.wait(5))
            return {'compile_reused':True}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'compile-status.json'
            with patch('concurrent.futures.ProcessPoolExecutor', side_effect=lambda **kw: ThreadPoolExecutor(kw['max_workers'])), \
                 patch('tplmachine.execution_plan._compile_group', side_effect=compile):
                with self.assertRaises(EDFExportError):
                    _compile_groups([group('bad'),group('good'),group('pending')],d,2,progress_path=path)
            status=json.loads(path.read_text())
            self.assertEqual(status['status'],'failed')
            self.assertEqual({k:r['status'] for k,r in status['kernels'].items()},
                             {'bad':'failed','good':'compiled','pending':'not_started'})
            self.assertTrue(status['kernels']['good']['reused'])

    def test_first_failure_does_not_submit_whole_model(self):
        calls = []
        def compile(request):
            calls.append(request[1][0])
            raise EDFExportError('TCL_COMPILE_FAILED', 'rejected')
        with patch('concurrent.futures.ProcessPoolExecutor', side_effect=lambda **kw: ThreadPoolExecutor(kw['max_workers'])), \
             patch('tplmachine.execution_plan._compile_group', side_effect=compile):
            with self.assertRaises(EDFExportError):
                _compile_groups([group(str(i)) for i in range(100)], '/tmp/a', 2)
        self.assertLessEqual(len(calls), 2)

    def test_materialized_contraction_is_checked_before_other_work(self):
        def spec(shape):
            return {'shape': shape, 'dtype': 'float32', 'stride': [shape[1], 1]}
        risky = {'key': 'risk', 'kind': 'fp32_contraction',
                 'specs': [spec([677,384]), spec([384,32])], 'fp32_contraction': {}}
        calls = []
        with patch('tplmachine.execution_plan._compile_group', side_effect=lambda r: calls.append(r[0])):
            keys, _ = _compile_groups([group('normal'), risky], '/tmp/a', 1)
        self.assertEqual(calls, ['fp32_contraction', 'relu'])
        self.assertEqual(list(keys), ['normal', 'risk'])
