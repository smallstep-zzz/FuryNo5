from pathlib import Path
import tempfile
import unittest
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from tplmachine.io import InputError, read_json
from tplmachine.improvement import Workspace, collect
from tplmachine.official_tools import parse_cycles, edf_csv
from tplmachine.research.improvement_model import contracts


class ImprovementTests(unittest.TestCase):
    def test_cycle_parser_does_not_treat_logs_or_estimates_as_measured_latency(self):
        self.assertEqual(parse_cycles(' 28422\n'), 28422)
        for text in ('0', '-1', 'nan', 'cycles:12', 'warning2\n12', '12.4', str(2**64)):
            with self.assertRaises(InputError):
                parse_cycles(text)
        from tplmachine.evidence import admit
        self.assertIn('not_hardware', admit({'source':'compiler_estimate'}, {})['reasons'])

    def test_shared_source_evaluated_once_across_roles_and_rerun(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / 'same.tc'; source.write_text('trusted test TCL')
            tasks = [{'source':str(source), 'model':'model', 'role':role, 'shape':[1,128,128],
                      'operator':'aten.mm.default', 'dtype':'bfloat16'} for role in ('gate','up')]
            calls = []
            def evaluate(*args, **kwargs):
                calls.append(args[0]);return {'status':'estimated', 'source_kind':'compiler_estimate', 'estimated_cycles':17}
            options = dict(tool={'available':True, 'evaluate_tcl':True, 'version':'test'}, evaluator=evaluate)
            first = collect(tasks, root/'data', root/'first', **options)
            second = collect(tasks, root/'data', root/'second', **options)
            self.assertEqual(len(calls), 1)
            self.assertEqual(first['logical_requests'], 2)
            self.assertEqual(second['logical_requests'], 2)
            self.assertEqual(second['new_tool_calls'], 0)
            self.assertEqual(second['npu_calls'], 0)

    def test_deduplicated_failures_route_kernel_repairs_to_fha(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Workspace(Path(temp)/'data')
            try:
                base = {'stage':'numerical','message':'NPU numerical oracle failed',
                        'operator':'aten.mm.default','dtype':'bfloat16','tool_scope':'same'}
                for key in ('a','b','b'):
                    work.issue(dict(base,sample_key=key,context={'shape':key}))
                work.issue(dict(base,stage='tool_evaluate',message='no compilable tactic',sample_key='c',context={}))
                report = work.report(Path(temp)/'report')
                self.assertEqual(report['unique_issue_groups'], 2)
                self.assertEqual(report['issue_occurrences'], 3)
                group = next(g for g in report['groups'] if g['owner']=='FHA')
                self.assertEqual(group['occurrences'], 2)
                packet = read_json(group['packet'])
                self.assertEqual(packet['facts']['dtype'], 'bfloat16')
                self.assertFalse(report['automatic_repair'])
                with self.assertRaises(InputError):
                    work.issue(dict(base,sample_key='huge',context={'inline_log':'x'*5000}))
            finally:
                work.close()

    def test_parallel_model_collectors_claim_one_evaluation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/'same.tc';source.write_text('shared source')
            calls=[];lock=threading.Lock()
            def evaluate(*args,**kwargs):
                with lock:calls.append(1)
                time.sleep(.04)
                return {'status':'estimated','source_kind':'compiler_estimate','estimated_cycles':3}
            task={'source':str(source),'model':'one','shape':[1,2,3]}
            def run(name):
                return collect([task],root/'data',root/name,
                    tool={'available':True,'evaluate_tcl':True},evaluator=evaluate)
            with ThreadPoolExecutor(max_workers=2) as pool:
                results=list(pool.map(run,('one','two')))
            self.assertEqual(len(calls),1)
            self.assertEqual(sum(r['new_tool_calls'] for r in results),1)

    def test_csv_keeps_mixed_program_observations_out_of_selector_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'edf.csv'
            path.write_text('device,name,cycle,prompt_sp\n100000200,Tokenwise1,42,0\n100000200,Tokenwise1,99,0\n0,host,123,0\n100000200,bad,-5,0\n')
            result = edf_csv(path)
            self.assertEqual(result['observations'],2)
            self.assertEqual(result['invalid_rows'],2)
            self.assertEqual(result['exact_edf_identity'],'unknown')
            self.assertFalse(result['selector_label_eligible'])
            path.write_text('"ClusterId(npu2pe0-3)","Tokenwise { input_size: 1 } #0",123\n')
            result=edf_csv(path)
            self.assertEqual(result['observations'],1)
            self.assertEqual(result['source_format'],'observed_2026_4_headerless_cluster')
            work=Workspace(Path(temp)/'data')
            try:
                one=work.ingest_profile(path,{'model':'demo'})
                work.ingest_profile(path,{'model':'demo'})
                self.assertEqual(work.report(Path(temp)/'report')['hardware_profile_files'],1)
                self.assertTrue(Path(one['path']).is_file())
            finally:work.close()
            path.write_text('wrong,header\na,b\n')
            with self.assertRaises(InputError):edf_csv(path)

    def test_config_uses_structure_not_model_alias_and_enforces_ceiling(self):
        config = dict(hidden_size=128,intermediate_size=256,num_hidden_layers=2,
                      num_attention_heads=4,num_key_value_heads=2,vocab_size=100)
        rows = contracts(config,'arbitrary-model-name',[1,4])
        self.assertEqual(len(rows),14)
        self.assertEqual(next(r for r in rows if r['role']=='k')['shape'],[1,128,64])
        with self.assertRaises(InputError):contracts(dict(config,hidden_size=100000),'too-big',[1])
        with self.assertRaises(InputError):contracts(config,'x',[0])
        with self.assertRaises(InputError):contracts(dict(config,num_experts=64),'moe',[1])

    def test_runtime_load_only_consumes_sealed_plan(self):
        import tclmachine
        decision={'schema':'tplmachine.measured-plan-selection.v1'}
        with patch('tplmachine.research.selected_runtime.prepare_selected',return_value='prepared') as prepare:
            self.assertEqual(tclmachine.load_plan(decision,{'b':2},{'c':3}), 'prepared')
        prepare.assert_called_once_with(decision,{'b':2},{'c':3})
        with self.assertRaises(InputError):
            tclmachine.load_plan({'schema':'tclmachine.compiler-surrogate.v1'}, {}, {})

    def test_generation_error_is_durable_not_a_kernel_repair(self):
        from tplmachine.research.improvement_model import run
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with patch('tplmachine.research.improvement_model.generate',side_effect=InputError('extractor gap')):
                with self.assertRaises(InputError):run(root/'config.json','new-model',root/'data',root/'report',rows=[1])
            self.assertEqual(read_json(root/'report/failure.json')['stage'],'workload_generation')
            self.assertEqual(read_json(root/'report/issues.json')['groups'][0]['owner'],'TCLMachine')


if __name__ == '__main__':
    unittest.main()
