import contextlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from tplmachine.io import InputError
from tplmachine.research.selected_runtime import prepare_selected,audit_trace_links,prepare_measured_plan


class Tensor:
    shape=(1,)
    dtype='torch.float32'
    device='furiosa:0'
    requires_grad=False
    def __init__(self,value):self.value=value
    def stride(self):return (1,)


class SelectedRuntimeTests(unittest.TestCase):
    def test_measured_entrypoint_binds_selected_not_first_candidate(self):
        metas=[{'candidate_id':'baseline'},{'candidate_id':'winner'}]
        decision={'selected_candidate_id':'winner'}
        with patch('tplmachine.research.selection.select_measured_plan',return_value=decision), \
             patch('tplmachine.research.selected_runtime.prepare_selected',return_value='bound') as bind:
            self.assertEqual(prepare_measured_plan(metas,[],{'sdk':'test'},baseline_id='baseline'),'bound')
        self.assertEqual(bind.call_args.args[1],metas[1])

    def prepared(self,root):
        meta={'output':root,'artifact_files':{'a.runnable':'sha-a','b.runnable':'sha-b'},
              'execution_dag':[{'artifact':'a.runnable','inputs':['i0'],'outputs':['mid']},
                               {'artifact':'b.runnable','inputs':['mid'],'outputs':['y']}],
              'runtime_input_specs':[{'shape':[1],'stride':[1],'dtype':'float32'}]}
        loaded=[]
        def load(path,sha):
            loaded.append((path.name,sha))
            delta={'a.runnable':1,'b.runnable':2}[path.name]
            return lambda value:[Tensor(value.value+delta)]
        binding={'decision_sha256':'decision','selected_candidate_id':'winner',
                 'selected_artifact_sha256':'bundle','binding_verified':True}
        with patch('tplmachine.research.selection.verify_binding',return_value=binding):
            runtime=prepare_selected({},meta,{},load_program=load,synchronize=lambda:None)
        return runtime,loaded

    def test_bound_winner_runs_full_dag_without_selecting_or_compiling_in_forward(self):
        runtime,loaded=self.prepared('/unused')
        self.assertEqual(loaded,[('a.runnable','sha-a'),('b.runnable','sha-b')])
        for _ in range(3):self.assertEqual(runtime(Tensor(4)).value,7)
        self.assertEqual(len(loaded),2)
        self.assertEqual(runtime.last_execution['calls'][1]['artifact_sha256'],'sha-b')
        self.assertEqual(runtime.last_execution['npu_execution'],'unknown')
        runtime.close()
        with self.assertRaises(InputError):runtime(Tensor(4))

    def test_wrong_input_stops_before_invocation(self):
        runtime,_=self.prepared('/unused');value=Tensor(0);value.shape=(2,)
        with self.assertRaises(InputError):runtime(value)
        self.assertIsNone(runtime.last_execution)

    def test_trace_collector_attributes_each_actual_invocation_including_reused_uid(self):
        runtime,_=self.prepared('/unused')
        @contextlib.contextmanager
        def profiler(path):
            yield
            Path(path).write_text(json.dumps({'traceEvents':[{'name':'npu::Task','args':{'uid':0}}]}))
        with tempfile.TemporaryDirectory() as root:
            output,audit=runtime.profile_call(Tensor(2),trace_dir=Path(root)/'traces',profiler_factory=profiler)
        self.assertEqual(output.value,5)
        self.assertEqual(audit['status'],'npu_trace_observed')
        self.assertEqual([r['artifact_sha256'] for r in audit['links']],['sha-a','sha-b'])

    def test_empty_trace_is_unknown_and_wrong_artifact_cannot_be_attributed(self):
        runtime,_=self.prepared('/unused');runtime(Tensor(0));receipt=runtime.last_execution
        traces=[{'artifact_sha256':'sha-a','events':[]},{'artifact_sha256':'sha-b','events':[]}]
        self.assertEqual(audit_trace_links(receipt,traces)['status'],'unknown')
        traces[0]['artifact_sha256']='wrong'
        with self.assertRaises(InputError):audit_trace_links(receipt,traces)
