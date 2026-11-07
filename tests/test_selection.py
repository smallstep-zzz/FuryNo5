"""Synthetic selection tests; SDK/device admission and file checks are mocked."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from tplmachine.io import InputError, digest
from tplmachine.research.selection import select_measured_plan, verify_binding


class MeasuredSelection(unittest.TestCase):
    def setUp(self):
        self.environment = {'sdk': 'synthetic', 'protocol': 'whole-L2-mean'}
        self.metas, self.rows = [], []
        for candidate, duration in [('baseline', 100), ('partitioned', 80)]:
            workload = {'query_id': 'query', 'model': 'synthetic-model',
                        'fixture_sha256': 'fixture', 'contract': {'inputs': [{'shape': [1, 8]}]}}
            meta = {'candidate_id': candidate, 'query_id': 'query', 'workload': workload,
                    'fixture_sha256': 'fixture', 'input_binding_sha256': 'binding',
                    'artifact_sha256': digest(candidate), 'cpu_oracle_passed': True,
                    'execution_dag': [{'artifact': candidate + '.runnable', 'inputs': ['i0'], 'outputs': ['y']}],
                    'runtime_input_specs': [{'shape': [1, 8], 'dtype': 'bfloat16', 'stride': [8, 1]}]}
            row = {'candidate_id': candidate, 'query_id': 'query', 'model': 'synthetic-model',
                   'input_binding_sha256': 'binding', 'artifact_sha256': meta['artifact_sha256'],
                   'duration_ns': duration, 'median_ns': 1 if candidate == 'baseline' else 1000,
                   'contract': {'statistic': 'arithmetic_mean_of_equal_repeat_blocks'},
                   'observed_environment': self.environment, 'numerical_passed': True}
            self.metas.append(meta); self.rows.append(row)
        self.admission = patch('tplmachine.research.selection.admit', side_effect=lambda row, env: {
            'accepted': row.get('numerical_passed') is True and row.get('observed_environment') == env,
            'reasons': ([] if row.get('numerical_passed') is True else ['correctness_or_completion'])
                       + ([] if row.get('observed_environment') == env else ['environment_mismatch'])})
        self.integrity = patch('tplmachine.research.selection.verify', return_value=True)
        self.admission.start(); self.integrity.start()
        self.addCleanup(self.admission.stop); self.addCleanup(self.integrity.stop)

    def select(self, **kwargs):
        return select_measured_plan(self.metas, self.rows, self.environment,
                                    baseline_id='baseline', **kwargs)

    def test_mean_winner_binds_exact_artifact(self):
        decision = self.select()
        self.assertEqual(decision['selected_candidate_id'], 'partitioned')
        self.assertEqual(decision['selected_duration_ns'], 80)
        self.assertEqual(decision['selected_measurement_sha256'], digest(self.rows[1]))
        binding = verify_binding(decision, self.metas[1], self.environment)
        self.assertTrue(binding['binding_verified'])
        self.assertEqual(binding['selected_artifact_sha256'], self.metas[1]['artifact_sha256'])

    def test_fast_incorrect_or_wrong_scope_candidate_excluded(self):
        for target, field, value in [
            ('row', 'numerical_passed', False), ('row', 'observed_environment', {'sdk': 'other'}),
            ('row', 'input_binding_sha256', 'other'), ('row', 'artifact_sha256', 'other'),
            ('meta', 'cpu_oracle_passed', False)]:
            with self.subTest(field=field):
                metas, rows = deepcopy(self.metas), deepcopy(self.rows)
                (rows[1] if target == 'row' else metas[1])[field] = value
                decision = select_measured_plan(metas, rows, self.environment, baseline_id='baseline')
                self.assertEqual(decision['selected_candidate_id'], 'baseline')
                self.assertEqual(len(decision['rejected']), 1)
        metas = deepcopy(self.metas)
        metas[1]['workload']['contract']['inputs'][0]['shape'] = [2, 8]
        self.assertEqual(select_measured_plan(metas, self.rows, self.environment,
                         baseline_id='baseline')['selected_candidate_id'], 'baseline')

    def test_baseline_kept_for_small_gain_or_tie(self):
        for duration in (98, 100):
            self.rows[1]['duration_ns'] = duration
            self.assertEqual(self.select()['selected_candidate_id'], 'baseline')

    def test_missing_or_rejected_baseline_and_duplicates_fail(self):
        self.rows[0]['numerical_passed'] = False
        with self.assertRaises(InputError): self.select()
        self.rows[0]['numerical_passed'] = True
        with self.assertRaises(InputError):
            select_measured_plan(self.metas, self.rows[1:], self.environment, baseline_id='baseline')
        with self.assertRaises(InputError):
            select_measured_plan(self.metas, self.rows + self.rows[:1], self.environment, baseline_id='baseline')
        with self.assertRaises(InputError):
            select_measured_plan(self.metas + self.metas[:1], self.rows, self.environment, baseline_id='baseline')

    def test_binding_rejects_tampered_decision_environment_shape_and_artifact(self):
        decision = self.select()
        tampered = dict(decision, selected_duration_ns=1)
        with self.assertRaises(InputError): verify_binding(tampered, self.metas[1], self.environment)
        with self.assertRaises(InputError): verify_binding(decision, self.metas[1], {'sdk': 'other'})
        with self.assertRaises(InputError): verify_binding(decision, self.metas[0], self.environment)
        for field, value in [('artifact_sha256', 'changed'), ('execution_dag', []),
                             ('runtime_input_specs', [{'shape': [2, 8]}])]:
            meta = dict(self.metas[1], **{field: value})
            with self.subTest(field=field), self.assertRaises(InputError):
                verify_binding(decision, meta, self.environment)
        with patch('tplmachine.research.selection.verify', return_value=False):
            with self.assertRaises(InputError): verify_binding(decision, self.metas[1], self.environment)
            with self.assertRaises(InputError): self.select()

    def test_predicted_or_invalid_duration_cannot_select(self):
        for field, value in [('duration_ns', float('nan')), ('duration_ns', -1),
                             ('contract', {'statistic': 'predicted_latency'})]:
            rows = deepcopy(self.rows); rows[1][field] = value
            result = select_measured_plan(self.metas, rows, self.environment, baseline_id='baseline')
            self.assertEqual(result['selected_candidate_id'], 'baseline')
