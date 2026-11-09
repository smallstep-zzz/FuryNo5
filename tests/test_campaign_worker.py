import argparse
from contextlib import contextmanager, nullcontext
import os
import types
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from tplmachine.io import InputError, read_json, write_json
from tplmachine.research import campaign_worker as worker
from tplmachine.research.improvement_model import contracts


class CampaignWorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def args(self, phase, **values):
        return argparse.Namespace(phase=phase, output=str(self.root / phase),
                                  data_root=str(self.root / 'data'), **values)

    def prepared(self):
        files = {}
        for name in ('source', 'edf', 'source_config', 'template'):
            path = self.root / name
            path.write_text(name)
            files[name] = worker.proof(path)
        task = {'model': 'example', 'role': 'up', 'shape': [1, 4, 8]}
        path = self.root / 'prepared.json'
        write_json(path, dict(files, task=task))
        return path

    def audit(self, passed=True):
        prepared = self.prepared()
        manifest = read_json(prepared)
        trace = self.root / 'trace.json'
        write_json(trace, {'traceEvents': [{'name': 'Runtime::Task', 'args': {'uid': 17}}]})
        audit = {'status': 'passed' if passed else 'failed', 'model': 'example', 'shape': [1, 4, 8],
                 'prepared': worker.proof(prepared), 'trace': str(trace),
                 'numerical': {'passed': True}, 'cpu_fallback': False,
                 'selector_label_eligible': False,
                 'evidence_files': [worker.proof(prepared), worker.proof(trace),
                                    *[manifest[k] for k in ('source', 'edf', 'source_config', 'template')]]}
        if not passed:
            audit.update(stage='numerical', first_error='oracle mismatch')
        path = self.root / 'audit.json'
        write_json(path, audit)
        return path

    def test_gpt2_config_aliases_preserve_fused_qkv_contract(self):
        tasks=contracts({'model_type':'gpt2','n_embd':768,'n_layer':12,'n_head':12,'n_inner':None,'vocab_size':50257},'gpt2',[1])
        self.assertEqual({t['role']:t['shape'] for t in tasks},{'qkv':[1,768,2304],'up':[1,768,3072],'down':[1,3072,768],'o':[1,768,768]})

    def test_tiny_ve_is_confined_to_observed_finite_corpus_dimensions(self):
        from tplmachine.research.improvement_model import tiny_ve_supported
        for shape in ((1,8,32),(32,8,8),(4,16,16)):self.assertTrue(tiny_ve_supported(shape))
        for shape in ((33,8,8),(1,768,3072),(1,32,32),(0,8,4)):self.assertFalse(tiny_ve_supported(shape))

    def test_mamba1_documented_projection_roles_without_attention(self):
        cfg = dict(model_type='mamba', hidden_size=768, intermediate_size=1536,
                   num_hidden_layers=24, state_size=16, expand=2, time_step_rank=48, conv_kernel=4)
        tasks = contracts(cfg, 'mamba-probe', [1])
        self.assertEqual({t['role']: t['shape'] for t in tasks}, {
            'in_proj': [1, 768, 3072], 'x_proj': [1, 1536, 80],
            'dt_proj': [1, 48, 1536], 'out_proj': [1, 1536, 768]})
        for changes in ({'expand': 3}, {'time_step_rank': 'auto'}, {'state_size': True},
                        {'num_hidden_layers': 100000}, {'model_type': 'mamba2'}):
            with self.subTest(changes=changes), self.assertRaises(InputError):
                contracts(dict(cfg, **changes), 'mamba-probe', [1])

    def test_phi_has_up_without_fictitious_gate_and_other_routes_keep_gate(self):
        cfg = dict(model_type='phi', hidden_act='gelu_new', hidden_size=64,
                   intermediate_size=256, num_hidden_layers=2, num_attention_heads=4)
        phi = contracts(cfg, 'phi', [1])
        self.assertEqual({t['role'] for t in phi}, {'up', 'down', 'q', 'k', 'v', 'o'})
        for family in ('llama', 'qwen2'):
            self.assertIn('gate', {t['role'] for t in contracts(dict(cfg, model_type=family), family, [1])})

    def test_collect_keeps_cpu_summary_on_probe_compile_error(self):
        task = {'shape': [1, 4, 8], 'source': 'example.tc'}
        with patch('tplmachine.research.improvement_model.run', return_value={'estimated': 3}) as improve, \
             patch('tplmachine.research.improvement_model.generate', return_value=[task]), \
             patch('tplmachine.research.watchdog.observe', return_value={'returncode': 1, 'log_tail': 'no tactic'}) as observe:
            result = worker.run_phase(self.args('collect', config='config.json', model='example', workers=4))
        self.assertEqual(result['stage'], 'compile')
        self.assertEqual(result['collection']['estimated'], 3)
        self.assertIn('summary', result)
        self.assertFalse(improve.call_args.kwargs['train'])
        self.assertEqual(improve.call_args.kwargs['rows'], worker.ROWS)
        self.assertEqual(observe.call_args.kwargs['timeout'], 900)
        command = observe.call_args.args[0]
        self.assertEqual(command[command.index('--cache-root') + 1], str((self.root / 'data/compiler-cache').resolve()))
        self.assertEqual(observe.call_args.kwargs['env']['RAYON_NUM_THREADS'], '5')
        self.assertEqual(read_json(self.root / 'collect/result.json')['status'], 'failed')

    def test_collect_extractor_failure_owned_by_reusable_workload_rule(self):
        with patch('tplmachine.research.improvement_model.run', side_effect=InputError('extractor gap')):
            result = worker.run_phase(self.args('collect', config='config.json', model='x', workers=4))
        self.assertEqual(result['stage'], 'workload_generation')
        self.assertEqual(result['stage_timings'][0]['stage'],'workload_generation')
        self.assertGreaterEqual(result['stage_timings'][0]['elapsed_s'],0)
        self.assertEqual(result['llm_usage']['calls'],0)

    def test_collect_compiles_retained_edf_and_provenance(self):
        source = self.root / 'probe.tc'; source.write_text('public TCL')
        config = self.root / 'config.json'; write_json(config, {'model_type': 'phi'})
        tasks = [{'model': 'example', 'role': 'up', 'shape': [1, 4, 8], 'source': str(source)},
                 {'model': 'example', 'role': 'down', 'shape': [1, 2, 8], 'source': str(source)}]
        def compile_probe(command, log, **kwargs):
            Path(command[command.index('--output') + 1]).write_bytes(b'EDF')
            return {'returncode': 0, 'wall_s': .5}
        with patch('tplmachine.research.improvement_model.run', return_value={'estimated': 3}), \
             patch('tplmachine.research.improvement_model.generate', return_value=tasks), \
             patch('tplmachine.research.watchdog.observe', side_effect=compile_probe):
            result = worker.run_phase(self.args('collect', config=str(config), model='example', workers=4))
        self.assertEqual(result['status'], 'passed')
        manifest = read_json(result['prepared_probe'])
        self.assertEqual(manifest['shape'], [1, 2, 8])
        worker.verify_files([manifest['source'], manifest['edf'], manifest['template']])

    def test_train_deduplicates_samples_and_retains_compiler_target(self):
        a = self.root / 'a.json'; b = self.root / 'b.json'; indexes = self.root / 'indexes.json'
        first = {'key': 'same', 'contexts': [{'model': 'a', 'shape': [1, 2, 3]}]}
        second = {'key': 'same', 'contexts': [{'model': 'b', 'shape': [1, 2, 3]}]}
        write_json(a, [first]); write_json(b, [first, second]); write_json(indexes, [str(a), str(b)])
        with patch('tplmachine.improvement.fit_tool_surrogate', return_value={
                'status': 'retain_constant', 'validation_mean_abs_log_error': .25}) as fit:
            result = worker.run_phase(self.args('train', indexes=str(indexes)))
        self.assertEqual(result['model_count'], 2)
        self.assertEqual(result['sample_count'], 1)
        self.assertEqual(result['objective_score'], .25)
        self.assertEqual(result['target'], 'compiler_estimated_cycles')
        self.assertFalse(result['hardware_predictor_changed'])
        self.assertEqual(len(read_json(result['sample_index'])[0]['contexts']), 2)
        self.assertEqual(Path(fit.call_args.args[1]), (self.root / 'train').resolve())

    def test_train_reads_sharded_indexes_without_treating_manifest_as_rows(self):
        from tplmachine.io import write_sample_index
        index=self.root/'sharded.json';paths=self.root/'indexes.json'
        rows=[{'key':str(i),'contexts':[{'model':'a','shape':[1,2,3]}]} for i in range(5)]
        write_sample_index(index,rows,shard_bytes=400);write_json(paths,[str(index)])
        self.assertIsInstance(read_json(index),dict)
        with patch('tplmachine.improvement.fit_tool_surrogate',return_value={'status':'retain_constant'}):
            result=worker.run_phase(self.args('train',indexes=str(paths)))
        self.assertEqual(result['sample_count'],5)

    def test_record_success_is_audit_not_performance_sample(self):
        result = worker.run_phase(self.args('record', audit=str(self.audit())))
        self.assertTrue(result['stored'])
        with sqlite3.connect(self.root / 'data/improvement.sqlite') as db:
            self.assertEqual(db.execute('select count(*) from audits').fetchone()[0], 1)
            self.assertEqual(db.execute('select count(*) from results').fetchone()[0], 0)
            self.assertEqual(db.execute('select count(*) from profiles').fetchone()[0], 0)

    def test_record_changed_trace_becomes_reusable_rule_issue(self):
        path = self.audit()
        (self.root / 'trace.json').write_text('{}')
        result = worker.run_phase(self.args('record', audit=str(path)))
        self.assertFalse(result['stored'])
        self.assertEqual(result['audit_status'], 'failed')
        self.assertEqual(result['owner_domain'], 'TCLMachine-rule')
        with sqlite3.connect(self.root / 'data/improvement.sqlite') as db:
            row = json.loads(db.execute('select record from issues').fetchone()[0])
        self.assertEqual(row['stage'], 'trace_evidence')
        self.assertEqual(row['owner_domain'], 'TCLMachine-rule')

    def test_record_cpu_route_rejected_even_with_valid_hashes(self):
        path = self.audit(); trace = self.root / 'trace.json'
        events = read_json(trace); events['traceEvents'].append({'name': 'run_by_cpu'})
        write_json(trace, events); audit = read_json(path)
        audit['evidence_files'] = [worker.proof(trace) if item['path'] == str(trace) else item
                                   for item in audit['evidence_files']]
        write_json(path, audit)
        self.assertFalse(worker.run_phase(self.args('record', audit=str(path)))['stored'])

    def test_failed_audit_is_processed_as_issue(self):
        result = worker.run_phase(self.args('record', audit=str(self.audit(False))))
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['audit_status'], 'failed')
        self.assertEqual(result['owner'], 'FHA')

    def test_existing_output_preserved(self):
        output = self.root / 'record'; output.mkdir()
        marker = output / 'marker'; marker.write_text('preserve')
        with self.assertRaises(InputError):
            worker.run_phase(self.args('record', audit='unused.json'))
        self.assertEqual(marker.read_text(), 'preserve')

    def test_execute_adopts_settings_lease_and_retries_only_empty_traces(self):
        self.check_execute_timing('73')

    def test_execute_direct_lease_wait_excluded_from_active_timing(self):
        self.check_execute_timing(None)

    def test_execute_accepts_bounded_multirow_probe(self):
        self.check_execute_timing(None, rows=3)

    def check_execute_timing(self, inherited_fd, rows=1):
        import tplmachine.research.l2_rules # retain module identity across mocked sys.modules scopes
        prepared = self.prepared()
        manifest = read_json(prepared)
        manifest['task']['shape'][0] = rows
        write_json(prepared, manifest)
        clock = [0]
        def monotonic():
            clock[0] += 1
            return clock[0]
        torch = types.ModuleType('torch')
        torch.bfloat16 = 'bfloat16'
        torch.set_num_threads = MagicMock(); torch.manual_seed = MagicMock()
        torch.randn = MagicMock(); torch.inference_mode = nullcontext
        torch.device = lambda value: value
        ft = MagicMock()
        profiler = types.ModuleType('furiosa.torch.profiler')
        traces = []
        @contextmanager
        def profile(path):
            self.assertEqual(ft.Runnable.return_value.to.return_value.call_count,20*len(traces))
            yield
            events = [{'name':'host_prepare'}] if len(traces) < 2 else [{'name': 'Runtime::Task', 'args': {'uid': 1}}]
            traces.append(path)
            write_json(path, {'traceEvents': events})
        profiler.Profiler = profile
        settings = types.ModuleType('fxbex.settings')
        adopted = []
        @contextmanager
        def npu_lock():
            adopted.append(os.environ.get('FXBEX_NPU_LOCK_FD'))
            clock[0] += 100
            yield 73
        settings.npu_lock = npu_lock
        furiosa = types.ModuleType('furiosa'); furiosa.torch = ft
        modules = {'torch': torch, 'furiosa': furiosa, 'furiosa.torch': ft,
                   'furiosa.torch.profiler': profiler, 'fxbex': types.ModuleType('fxbex'),
                   'fxbex.settings': settings}
        with patch('tplmachine.research.npu_lease.npu_lease', npu_lock), patch.dict('sys.modules', modules), patch.dict(os.environ, clear=True), \
             patch('tplmachine.research.watchdog.memory_budget', return_value={
                 'available_bytes': 10**12, 'reserve_bytes': 1024}), \
             patch('tplmachine.research.l2_rules.compare', return_value={'passed': True}), \
             patch('tplmachine.research.campaign_worker.time.monotonic', side_effect=monotonic):
            if inherited_fd is not None:
                os.environ['FXBEX_NPU_LOCK_FD'] = inherited_fd
            result = worker.run_phase(self.args('execute', prepared=str(prepared)))
        self.assertEqual(result['status'], 'passed', result)
        self.assertEqual(adopted, [inherited_fd])
        self.assertGreaterEqual(result['npu_admission_wait_s'], 100)
        self.assertEqual(result['execution_with_admission_wait_s'] - result['execution_wall_s'],
                         result['npu_admission_wait_s'])
        self.assertLess(result['execution_wall_s'], result['npu_admission_wait_s'])
        self.assertEqual(len(traces), 3)
        self.assertEqual(len(result['profiled_calls_s']), 3)
        self.assertIn('load_s', result)
        self.assertGreaterEqual(result['execution_wall_s'], result['profiled_call_s'])
        self.assertFalse(result['selector_label_eligible'])
        self.assertNotIn('samples_ns', result)
        self.assertEqual(result['profiling_scope'],'program load and 20 completed resident calls')
        self.assertEqual(ft.current_stream.return_value.synchronize.call_count, 61)
        ft.config.set_cpu_fallback.assert_called_once_with(False)
        ft.ir.Runnable.from_serialized_edf.assert_called_once_with(b'edf')

    def test_corrupt_prepared_is_resource_failure_without_sdk(self):
        path = self.prepared(); (self.root / 'edf').write_text('changed')
        result = worker.run_phase(self.args('execute', prepared=str(path)))
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['stage'], 'resource_admission')


if __name__ == '__main__':
    unittest.main()
