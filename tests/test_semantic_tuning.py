import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from tplmachine.aten import AtenCandidate, TensorSpec
from tplmachine.contracts import Registry
from tplmachine.io import InputError, digest
from tplmachine.research.rules import SchedulePlan
from tplmachine.research.tuning import aten_contract, registry_snapshot, retune_requests, shortlist, cost_hint


class SemanticTuning(unittest.TestCase):
    def candidate(self, target='aten.mm.default', kind='mm', stride=(8, 1)):
        return AtenCandidate(target, 'test', kind, 'test',
                             (TensorSpec((2, 8), 'torch.bfloat16', stride),
                              TensorSpec((8, 4), 'torch.bfloat16', (4, 1))), (2, 4), 'test')

    def test_aliases_share_contract_but_not_stride_or_bias(self):
        mm = aten_contract(self.candidate())
        self.assertEqual(digest(mm), digest(aten_contract(self.candidate('aten.matmul.default'))))
        self.assertNotEqual(digest(mm), digest(aten_contract(self.candidate(stride=(1, 2)))))
        self.assertNotEqual(digest(mm), digest(aten_contract(self.candidate('aten.linear.default', 'linear'))))

    def test_new_implementation_only_requests_affected_regions(self):
        with tempfile.TemporaryDirectory() as directory:
            registry = Registry(Path(directory) / 'registry.json')
            first = aten_contract(self.candidate())
            second = dict(first, output_shape=[2, 5])
            before = registry_snapshot(registry, [first, second], 'sdk', {'fusion': 8})
            registry.register({'id': 'tcl-mm-v2', 'contract': first, 'source_hash': 'new',
                               'dependencies': [], 'compiler': 'sdk', 'tests': ['numerical'],
                               'evidence': {'numerical_passed': True}, 'unsupported': []})
            after = registry_snapshot(registry, [first, second], 'sdk', {'fusion': 8})
            result = retune_requests(before, after)
            self.assertEqual([r['region_sha256'] for r in result['requests']], [digest(first)])
            self.assertFalse(result['serving_plans_modified'])
            self.assertEqual(retune_requests(after, after)['requests'], [])
            changed = registry_snapshot(registry, [first, second], 'sdk', {'fusion': 4})
            self.assertEqual(len(retune_requests(after, changed)['requests']), 2)

    def test_baseline_exploration_and_estimates_do_not_promote(self):
        plans = [SchedulePlan(), SchedulePlan(split=2), SchedulePlan(split=4), SchedulePlan(flatten=True)]
        estimates = {digest(asdict(p)): {'plan_sha256': digest(asdict(p)),
                     'environment_sha256': 'env', 'source': 'official', 'unit': 'cycles', 'value': v}
                     for p, v in zip(plans[:3], [9999, 8, 1])}
        selected, report = shortlist(plans, 3, estimates, 'env')
        self.assertEqual(selected, [0, 3, 2])
        self.assertFalse(report['runtime_promotion'])
        self.assertEqual(shortlist(plans, 1, estimates, 'env')[0], [0])
        bad = {k: dict(v, environment_sha256='old') for k, v in estimates.items()}
        self.assertEqual(shortlist(plans, 3, bad, 'env')[0], [0, 1, 2])
        estimates[digest(asdict(plans[2]))]['unit'] = 'ns'
        with self.assertRaises(InputError): shortlist(plans, 3, estimates, 'env')

    def test_serving_rejects_search_before_creating_workspace(self):
        from tplmachine.research.pipeline import run_queries
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'forbidden'
            with self.assertRaises(InputError): run_queries([], path, {'mode': 'serving'})
            self.assertFalse(path.exists())

    def test_cost_provider_adapter_never_promotes_or_invents_unknown(self):
        plan = SchedulePlan()
        observation = {'estimated_cycles': 123, 'unit': 'cycles', 'value_origin': 'official_estimator'}
        hint = cost_hint(plan, observation, {'sdk': 'installed'})
        self.assertFalse(hint['runtime_promotion'])
        self.assertEqual(hint['source'], 'official')
        self.assertIsNone(cost_hint(plan, dict(observation, value_origin='hardware_measured'), {}))
        self.assertIsNone(cost_hint(plan, dict(observation, estimated_cycles=float('nan')), {}))

    def test_uncertain_candidate_gets_a_measured_exploration_slot(self):
        plans = [SchedulePlan(), SchedulePlan(split=2), SchedulePlan(split=4)]
        hints = {digest(asdict(p)): {'plan_sha256': digest(asdict(p)),
                 'environment_sha256': 'env', 'source': 'surrogate', 'unit': 'cycles',
                 'value': v, 'explore': i == 1}
                 for i, (p, v) in enumerate(zip(plans, [10, 999, 1]))}
        self.assertEqual(shortlist(plans, 2, hints, 'env')[0], [0, 1])

    def test_duplicate_plans_and_invalid_budget_fail(self):
        with self.assertRaises(InputError): shortlist([SchedulePlan()] * 2, 2, {}, 'env')
        with self.assertRaises(InputError): shortlist([SchedulePlan()], 0, {}, 'env')

    def test_pipeline_writes_bounded_shortlist_and_keeps_reproduction(self):
        from tplmachine.research.pipeline import candidate_jobs
        contract = {'family': 'linear', 'attributes': {'bias': False, 'out_features': 8},
                    'inputs': [{'shape': [2, 8], 'dtype': 'bfloat16', 'stride': [8, 1]}],
                    'outputs': [{'shape': [2, 8], 'dtype': 'bfloat16', 'stride': [8, 1]}]}
        workload = {'contract': contract, 'query_id': 'q', 'fixture_sha256': 'fixture'}
        with tempfile.TemporaryDirectory() as directory:
            jobs = candidate_jobs(workload, directory, 2, 'env', estimates={})
            self.assertEqual(len(jobs), 2)
            self.assertEqual(jobs[0]['plan'], asdict(SchedulePlan()))
            with self.assertRaises(InputError):
                candidate_jobs(workload, directory, 2, 'env', selected_plans=[], estimates={})
