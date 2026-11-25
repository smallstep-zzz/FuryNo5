from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tplmachine.io import InputError, read_json, write_json
from tplmachine.tcl_audit import audit, inventory, rank


TOOL = {'available': True, 'evaluate_tcl': True, 'version': 'fake-contract-test'}


class TCLAuditTests(unittest.TestCase):
    def test_fractional_stdout_is_rejected_instead_of_truncated(self):
        from tplmachine.official_tools import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.tc';source.write_text('trusted TCL')
            for index,raw in enumerate(('0.0004\n','0.9\n','1.9\n')):
                with self.subTest(raw=raw):
                    def observe(command,log,*,timeout,env):
                        log.write_text(raw)
                        return dict(returncode=0)
                    with patch('tplmachine.research.watchdog.observe',side_effect=observe):
                        result=evaluate(source,dict(TOOL,executable='fake-tcc'),root/str(index),compile_threads=1)
                    self.assertEqual(result['status'],'failed')
                    self.assertIsNone(result['estimated_cycles'])
                    self.assertNotIn('reported_cycles',result)
                    self.assertEqual((root/str(index)/'evaluate.log').read_text(),raw)

    def test_zero_estimator_answer_is_not_free_execution_or_a_training_label(self):
        from tplmachine.official_tools import evaluate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);source = root/'source.tc';source.write_text('trusted TCL')

            def observe(command, log, *, timeout, env):
                self.assertEqual(env['RAYON_NUM_THREADS'], '8')
                self.assertNotIn('--output', command)
                log.write_text('0\n')
                return dict(returncode=0)

            with patch('tplmachine.research.watchdog.observe', side_effect=observe):
                result = evaluate(source, dict(TOOL, executable='fake-tcc'), root/'result', compile_threads=8)
            self.assertEqual(result['status'], 'unmodeled')
            self.assertEqual(result['reported_cycles'], 0)
            self.assertIsNone(result['estimated_cycles'])
            self.assertFalse(result['selector_label_eligible'])
            self.assertFalse(result['hardware_measured'])
    def test_source_only_needs_no_edf_and_reuses_across_models_and_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'model-a.tc').write_text('identical trusted TCL')
            (root/'model-b.tc').write_text('identical trusted TCL')
            calls = []

            def evaluate(*args, **kwargs):
                calls.append(1)
                return dict(status='estimated', source_kind='compiler_estimate', estimated_cycles=23)

            options = dict(sources=[root/'model-a.tc', root/'model-b.tc'], data_root=root/'cache',
                           tool=TOOL, evaluator=evaluate)
            first = audit(output=root/'first', **options)
            second = audit(output=root/'second', **options)
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(first['rows']), 1)
            self.assertEqual(len(first['rows'][0]['contexts']), 2)
            self.assertEqual(second['new_tool_calls'], 0)
            self.assertFalse(first['edf_generation'])
            self.assertEqual(first['npu_calls'], 0)
            self.assertLessEqual(first['worker_budget']['total'], 16)
            self.assertTrue((root/'first/REPORT.md').exists())

    def test_plan_weights_usage_without_opening_or_requiring_edf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = root/'kernel/contract.json'
            write_json(contract, dict(graph_metadata='public test TCL', edf_sha256='a'*64,
                       tcl_rule='test_rule', inputs=[dict(shape=[2], dtype='float32', stride=[1])],
                       outputs=[dict(shape=[2], dtype='float32', stride=[1])]))
            plan = root/'plan/execution-plan.json'
            write_json(plan, dict(kernels={'k': dict(edf_path=str(contract.parent/'missing.edf'), edf_sha256='a'*64)},
                       entries={'forward': dict(steps=[dict(kernel='k', scope='arbitrary.layer')]*3)}))
            rows, issues = inventory(plans=[plan])
            self.assertFalse(issues)
            self.assertEqual(rows[0]['contexts'][0]['calls'], 3)
            result = audit(plans=[plan], output=root/'out', data_root=root/'cache', tool=TOOL,
                           evaluator=lambda *a, **k: dict(status='estimated', source_kind='compiler_estimate', estimated_cycles=7))
            self.assertEqual(result['rows'][0]['estimated_serial_cycles_sum'], 21)
            self.assertEqual(result['plans'][0]['estimated_calls'], 3)
            self.assertEqual(result['plans'][0]['known_serial_cycles_sum'], 21)
            self.assertEqual(result['families'], [dict(operator='test_rule', kernels=1, estimated=1,
                                                     zero_cycle_unmodeled=0, unavailable=0)])

    def test_bad_contract_hash_and_unknown_kernel_are_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = root/'kernel/contract.json'
            write_json(contract, dict(graph_metadata='changed TCL', edf_sha256='a'*64,
                                     source_identity={'source_sha256': 'b'*64}))
            plan = root/'execution-plan.json'
            write_json(plan, dict(kernels={'k': dict(edf_path=str(contract.parent/'missing.edf'), edf_sha256='a'*64)},
                                 entries={'forward': dict(steps=[dict(kernel='k'), dict(kernel='missing')])}))
            rows, issues = inventory(plans=[plan])
            self.assertEqual(rows, [])
            self.assertEqual(len(issues), 2)
            self.assertIn('hash mismatch', issues[0]['error'])

    def test_failed_estimator_is_unknown_and_reported_not_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'source.tc';source.write_text('trusted TCL')
            result = audit(sources=[source], output=root/'out', data_root=root/'cache', tool=TOOL,
                           evaluator=lambda *a, **k: dict(status='failed', message='no compilable tactic', estimated_cycles=None))
            self.assertEqual(result['rows'][0]['status'], 'estimate_unavailable')
            self.assertIsNone(result['rows'][0]['estimated_cycles'])
            self.assertEqual(result['rows'][0]['failure'], 'no compilable tactic')
            self.assertEqual(read_json(root/'out/batches/0/issues.json')['unique_issue_groups'], 1)

    def test_missing_tool_still_writes_honest_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'source.tc';source.write_text('trusted TCL')
            result = audit(sources=[source], output=root/'out', data_root=root/'cache', tool={'available': False})
            self.assertEqual(result['status'], 'tool_unavailable')
            self.assertEqual(result['estimated'], 0)
            self.assertTrue((root/'out/REPORT.md').exists())

    def test_entirely_missing_input_writes_failure_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = audit(plans=[root/'missing-plan.json'], output=root/'out', data_root=root/'cache', tool=TOOL)
            self.assertEqual(result['status'], 'no_valid_sources')
            self.assertEqual(result['plans'][0]['discovery_issues'], 1)
            self.assertIsNone(result['plans'][0]['known_serial_cycles_sum'])
            self.assertTrue((root/'out/REPORT.md').exists())

    def test_baseline_needs_same_declared_contract_and_target(self):
        context = dict(contract_key='same', calls=3, operator='a')
        old = dict(tcl_sha256='old', status='estimated', estimated_cycles=10, contexts=[context])
        baseline = dict(schema='furyno5.tcl-audit.v1', target='renegade-8pe', rows=[old])
        rows = [dict(tcl_sha256='new', text='different implementation', contexts=[context])]
        result = rank(rows, {'new': dict(status='estimated', estimated_cycles=20)}, target='renegade-8pe', baseline=baseline)
        self.assertEqual(result[0]['comparisons'][0]['ratio'], 2)
        self.assertTrue(result[0]['comparisons'][0]['review'])
        self.assertEqual(result[0]['comparisons'][0]['semantic_equivalence'], 'not_established_by_metadata')
        with self.assertRaises(InputError):
            rank(rows, {}, target='renegade-8pe-4chip', baseline=baseline)
        self.assertEqual(rank(rows, {}, target='renegade-8pe')[0]['comparisons'], [])

    def test_invalid_budgets_and_ambiguous_baseline(self):
        with self.assertRaises(InputError):
            audit(output='unused', workers=8, total_threads=4)
        context = dict(contract_key='same', calls=1)
        baseline = dict(schema='furyno5.tcl-audit.v1', target='renegade-8pe', rows=[
            dict(tcl_sha256=key, status='estimated', estimated_cycles=10, contexts=[context]) for key in ('one', 'two')])
        result = rank([dict(tcl_sha256='new', contexts=[context])], {'new': dict(status='estimated', estimated_cycles=20)},
                      target='renegade-8pe', baseline=baseline)
        self.assertEqual(result[0]['comparisons'][0]['status'], 'ambiguous_baseline')


if __name__ == '__main__':
    unittest.main()
