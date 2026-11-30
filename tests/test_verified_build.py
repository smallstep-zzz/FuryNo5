"""Qualification failures must not publish a usable-looking FXB."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tplmachine.verified_worker import trace_evidence
try:
    import torch
except ImportError:
    torch = None


class TraceTests(unittest.TestCase):
    def test_each_step_needs_correlated_task_not_unrelated_activity(self):
        entry = {'steps': [{'kernel': 'k', 'inputs': ['x']}]}
        marker = 'execution_plan::forward::0::k'
        with self.assertRaises(ValueError):
            trace_evidence([{'name': marker}, {'name': 'other::Task'}], 'forward', entry)
        result = trace_evidence([{'name': marker}, {'name': 'x::Task::' + marker}], 'forward', entry)
        self.assertEqual(result['npu_steps'], [marker])
        with self.assertRaises(ValueError):
            trace_evidence([{'name': marker}, {'name': 'x::Task::' + marker}, {'name': 'run_by_cpu'}], 'forward', entry)

    def test_timeout_terminates_only_replay_process_group(self):
        from tplmachine.verified_build import _run_worker
        import subprocess
        from unittest.mock import Mock
        process = Mock(pid=123456)
        process.wait.side_effect = [subprocess.TimeoutExpired('worker', 1), 0]
        with tempfile.TemporaryDirectory() as temp, patch('tplmachine.verified_build.subprocess.Popen', return_value=process), patch('tplmachine.verified_build.os.killpg') as terminate:
            with self.assertRaises(TimeoutError):
                _run_worker(Path(temp) / 'spec.json', 1)
            self.assertEqual(terminate.call_args.args[0], 123456)

    def test_constant_exception_cannot_hide_inputful_step(self):
        marker = 'execution_plan::forward::0::k'
        entry = {'steps': [{'kernel': 'k', 'inputs': []}]}
        with self.assertRaises(ValueError):
            trace_evidence([{'name': marker}], 'forward', entry)
        kernels = {'k': {'execution_kind': 'static_value_preparation'}}
        self.assertEqual(trace_evidence([{'name': marker}], 'forward', entry, kernels=kernels)['constant_steps_without_task'], [marker])
        with self.assertRaises(ValueError):
            trace_evidence([{'name': marker}], 'forward', {'steps': [{'kernel': 'k', 'inputs': ['x']}]}, kernels=kernels)

    def test_task_from_another_call_cannot_fill_missing_evidence(self):
        entry = {'steps': [{'kernel': 'k', 'inputs': ['x']}]}
        marker = 'execution_plan::forward::0::k'
        events = [{'name': 'qualification_call::0', 'ph': 'X', 'ts': 0, 'dur': 10},
                  {'name': marker, 'ph': 'X', 'ts': 1, 'dur': 2},
                  {'name': 'x::Task::' + marker, 'ph': 'X', 'ts': 20, 'dur': 2}]
        with self.assertRaises(ValueError):trace_evidence(events, 'forward', entry, call_label='qualification_call::0')
        events[2]['ts'] = 2
        self.assertEqual(trace_evidence(events, 'forward', entry, call_label='qualification_call::0')['npu_steps'], [marker])
        events.append(dict(events[0]))
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            trace_evidence(events, 'forward', entry, call_label='qualification_call::0')


@unittest.skipIf(torch is None, 'optional torch is unavailable')
class BuildTests(unittest.TestCase):
    def test_integer_outputs_cannot_pass_float_tolerance(self):
        from tplmachine.verified_worker import assert_output_close
        for dtype in (torch.int64, torch.int32):
            with self.assertRaises(AssertionError):
                assert_output_close(torch.tensor([10001], dtype=dtype),
                                    torch.tensor([10000], dtype=dtype), atol=100, rtol=1)
        with self.assertRaises(AssertionError):
            assert_output_close(torch.tensor([False]), torch.tensor([True]), atol=100, rtol=1)

    def test_late_graph_rewrite_is_rejected_before_compiler(self):
        from tplmachine.verified_build import build_verified_model, VerifiedBuildError
        class Source(torch.nn.Module):
            def forward(self, x): return torch.relu(x)
        class Wrong(torch.nn.Module):
            def forward(self, x): return torch.relu(x) + 1
        args = (torch.ones(1, 8),)
        wrong = torch.export.export(Wrong().eval(), args, strict=False)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'model.fxb'
            with patch('tplmachine.vision_normalization.normalize_vision_inference', return_value=wrong), \
                 patch('tplmachine.execution_plan._compile_groups') as compiler:
                with self.assertRaises(VerifiedBuildError):
                    build_verified_model(Source().eval(), args, output,
                                         validation_inputs=[(torch.zeros(1,8),)], atol=0, rtol=0)
                compiler.assert_not_called()
            result = json.loads(Path(str(output)+'.verified/result.json').read_text())
            self.assertEqual(result['stage'], 'prepared_validation')
            self.assertFalse(output.exists())

    def test_native_norm_and_packed_layout_reach_planning_with_same_policy(self):
        from tplmachine.verified_build import build_verified_model, VerifiedBuildError

        class Norm(torch.nn.Module):
            def forward(self, x):
                return torch.nn.functional.layer_norm(x, (4,)).permute(0, 3, 1, 2)

        x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'layout.fxb'
            with patch('tplmachine.execution_plan.export_model', side_effect=RuntimeError('stop at plan')) as plan:
                with self.assertRaisesRegex(VerifiedBuildError, 'stop at plan'):
                    build_verified_model(Norm().eval(), (x,), path, validation_inputs=[(x.flip(-1),)],
                                         atol=0, rtol=0, output_layout='contiguous', preserve_layer_norm=True)
            self.assertEqual(plan.call_args.kwargs['output_layout'], 'contiguous')
            self.assertTrue(plan.call_args.kwargs['preserve_layer_norm'])
            graph = plan.call_args.args[0].graph
            self.assertTrue(any(node.target==torch.ops.aten.layer_norm.default for node in graph.nodes))
            result = json.loads(Path(str(path)+'.verified/result.json').read_text())
            self.assertEqual(result['normalization_validation']['status'], 'passed')
            self.assertEqual(len(result['normalization_validation']['output_layout']['copies']), 1)

    def test_normalization_mismatch_stops_before_any_compilation_or_replay(self):
        from tplmachine.verified_build import build_verified_model,VerifiedBuildError
        class Source(torch.nn.Module):
            def forward(self,x):return x*2
        class Changed(torch.nn.Module):
            def forward(self,x):return x*3
        args=(torch.ones(1,2),)
        wrong=torch.export.export(Changed(),args,strict=False)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'bad.fxb'
            with patch('tplmachine.graph_capture.capture_for_export',return_value=wrong),patch('tplmachine.execution_plan.export_model') as compile,patch('tplmachine.verified_build._run_worker') as replay:
                with self.assertRaises(VerifiedBuildError):
                    build_verified_model(Source().eval(),args,path,validation_inputs=[(torch.zeros(1,2),)],atol=0,rtol=0)
                compile.assert_not_called();replay.assert_not_called()
            result=json.loads(Path(str(path)+'.verified/result.json').read_text())
            self.assertEqual(result['stage'],'normalization_validation')
            self.assertEqual(result['normalization_validation']['status'],'failed')
            self.assertFalse(path.exists())
    def test_changed_input_required_before_export(self):
        from tplmachine.verified_build import build_verified_model
        model = torch.nn.Linear(2, 2).eval().requires_grad_(False)
        x = torch.ones(1, 2)
        with tempfile.TemporaryDirectory() as temp:
            with patch('tplmachine.execution_plan.export_model') as export:
                with self.assertRaisesRegex(ValueError, 'genuinely changed'):
                    build_verified_model(model, (x,), Path(temp) / 'm.fxb', validation_inputs=[(x.clone(),)], atol=0, rtol=0)
                export.assert_not_called()

    def test_failed_export_preserves_evidence_and_no_final_output(self):
        from tplmachine.verified_build import build_verified_model, VerifiedBuildError
        model = torch.nn.Linear(2, 2).eval().requires_grad_(False)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'm.fxb'
            with patch('tplmachine.execution_plan.export_model', side_effect=RuntimeError('compiler rejected')):
                with self.assertRaises(VerifiedBuildError):
                    build_verified_model(model, (torch.ones(1, 2),), path, validation_inputs=[(torch.zeros(1, 2),)], atol=0, rtol=0)
            self.assertFalse(path.exists())
            receipt = json.loads((Path(str(path) + '.verified') / 'result.json').read_text())
            self.assertEqual(receipt['status'], 'failed')
            self.assertEqual(receipt['stage'], 'export')

    def exercise_replay(self, replay, *, supply_evidence=True):
        from tplmachine.verified_build import build_verified_model
        class Cell(torch.nn.Module):
            def forward(self, x, state):
                y = x + state
                return y, y
        model = Cell().eval()
        plan = {'tensors': {}, 'entries': {}}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'm.fxb'
            def export(model, inputs, candidate, **options):
                candidate.write_bytes(b'qualified-edf-package')
                return {'status': 'built_not_runtime_validated'}
            def worker(spec, timeout):
                from tplmachine.verified_build import _sha
                result = replay(spec, timeout)
                if supply_evidence:
                    calls = []
                    for i, _ in enumerate(json.loads(spec.read_text())['calls']):
                        trace = spec.parent / f'trace-{i:04d}.json'; trace.write_text('{"traceEvents":[]}')
                        calls.append({'cpu_routes': 0, 'trace': trace.name, 'trace_sha256': _sha(trace)})
                    result.update(qualification_bindings={'offline_fixture': True}, calls=calls)
                (spec.parent / 'replay.json').write_text(json.dumps(result))
                return result
            with patch('tplmachine.execution_plan.export_model', side_effect=export), patch('fxbex.execution_fxb.read_execution_plan', return_value=plan), patch('tplmachine.verified_build._run_worker', side_effect=worker), patch('fxbex.qualification.qualification_bindings', return_value={'offline_fixture': True}):
                result = build_verified_model(model, (torch.ones(1, 2), torch.zeros(1, 2)), path,
                    validation_inputs=[(torch.full((1, 2), 2.),)], atol=0, rtol=0, repeats=1,
                    state_inputs={1: 's'}, state_updates={'s': 1})
                self.assertTrue(path.exists())
                self.assertEqual(result['status'], 'verified')
                receipt = json.loads(Path(result['qualification']).read_text())
                self.assertEqual(receipt['schema'], 'tclmachine.qualification-receipt.v1')
                self.assertEqual(receipt['evidence']['call_count'], 4)
                return result

    def test_reference_tracks_state_and_reset(self):
        from safetensors.torch import load_file
        def replay(spec, timeout):
            data = json.loads(spec.read_text())
            self.assertNotIn('weights/model.safetensors.index.json', data['files'])
            expected = [load_file(str(spec.parent / c['expected'][0]))['value'][0, 0].item() for c in data['calls']]
            self.assertEqual(expected, [1, 3, 5, 1])
            self.assertEqual([c['reset'] for c in data['calls']], [True, False, False, True])
            return {'status': 'verified'}
        self.exercise_replay(replay)

    def test_failed_replay_never_publishes(self):
        from tplmachine.verified_build import VerifiedBuildError
        with self.assertRaises(VerifiedBuildError):
            self.exercise_replay(lambda spec, timeout: (_ for _ in ()).throw(RuntimeError('numerical mismatch')))

    def test_missing_trace_evidence_never_publishes(self):
        from tplmachine.verified_build import VerifiedBuildError
        with self.assertRaisesRegex(VerifiedBuildError, 'matching qualification evidence'):
            self.exercise_replay(lambda spec, timeout: {'status': 'verified'}, supply_evidence=False)

    def test_cpu_reference_input_mutation_is_rejected(self):
        from tplmachine.verified_build import build_verified_model, VerifiedBuildError
        class Mutates(torch.nn.Module):
            def forward(self, x):return x.add_(1)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'bad.fxb'
            def export(model, inputs, candidate, **options):
                candidate.write_bytes(b'package')
                return {}
            with patch('tplmachine.execution_plan.export_model', side_effect=export), patch('fxbex.execution_fxb.read_execution_plan', return_value={'tensors': {}}):
                with self.assertRaisesRegex(VerifiedBuildError, 'read-only input/state|state mutation'):  # main's export check may refuse first
                    build_verified_model(Mutates().eval(), (torch.ones(1, 2),), output,
                                         validation_inputs=[(torch.zeros(1, 2),)], atol=0, rtol=0)
            self.assertFalse(output.exists())

    def test_changed_weights_or_package_after_replay_never_publishes(self):
        from tplmachine.verified_build import VerifiedBuildError
        def tamper(spec, timeout):
            (spec.parent / 'candidate.fxb').write_bytes(b'changed')
            return {'status': 'verified'}
        with self.assertRaises(VerifiedBuildError):
            self.exercise_replay(tamper)


if __name__ == '__main__':
    unittest.main()
