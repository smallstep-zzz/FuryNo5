import copy
import contextlib
import io
import json
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tplmachine.io import InputError, digest
from tplmachine.research.mlp_egraph import EGraph, propose
from tplmachine.research.rules import SchedulePlan


def contract():
    shapes = [[1, 128], [256, 128], [256, 128], [128, 256]]
    return {'family': 'gated_mlp', 'state': 'stateless', 'mutation': 'none',
            'attributes': {'rows': 1, 'hidden': 128, 'intermediate': 256, 'activation': 'silu'},
            'inputs': [{'shape': x, 'stride': [x[1], 1], 'dtype': 'bfloat16'} for x in shapes],
            'outputs': [{'shape': [1, 128], 'dtype': 'bfloat16'}]}


class MlpEGraphTests(unittest.TestCase):
    def test_rebuild_propagates_congruence_and_hashconses(self):
        graph = EGraph()
        a, b = graph.add('a'), graph.add('b')
        fa, fb = graph.add('f', (a,)), graph.add('f', (b,))
        self.assertNotEqual(graph.find(fa), graph.find(fb))
        graph.union(a, b); graph.rebuild()
        self.assertEqual(graph.find(fa), graph.find(fb))
        self.assertEqual(graph.add('f', (a,)), graph.add('f', (b,)))

    def test_saturation_keeps_baseline_and_adds_composed_variants(self):
        plans, report = propose(contract())
        self.assertEqual(plans[0], SchedulePlan())
        self.assertEqual(len(plans), 8)
        self.assertTrue(report['saturated'])
        self.assertLessEqual(report['e_nodes'], 64)
        self.assertIn(SchedulePlan(pack_gate=True, split=4), plans)
        self.assertEqual(len({digest(asdict(p)) for p in plans}), len(plans))
        self.assertEqual(propose(contract(), limit=3)[0], plans[:3])
        self.assertFalse(report['runtime_promotion'])

    def test_rejects_state_precision_stride_and_unbounded_search(self):
        c = contract()
        for change in ('state', 'dtype', 'stride', 'size', 'bias', 'output'):
            v = copy.deepcopy(c)
            if change == 'state': v['state'] = 'recurrent'
            if change == 'dtype': v['inputs'][0]['dtype'] = 'float32'
            if change == 'stride': v['inputs'][0]['stride'] = [1, 1]
            if change == 'size': v['attributes']['rows'] = 33
            if change == 'bias': v['attributes']['bias'] = True
            if change == 'output': v['outputs'][0]['dtype'] = 'float32'
            with self.subTest(change=change), self.assertRaises(InputError): propose(v)
        with self.assertRaises(InputError): propose(c, limit=99)
        with self.assertRaises(InputError): propose(c, max_iterations=99)

    def test_node_and_iteration_limits_are_enforced(self):
        graph = EGraph(max_nodes=1); graph.add('a')
        with self.assertRaises(InputError): graph.add('b')
        plans, report = propose(contract(), max_iterations=1)
        self.assertEqual(plans[0], SchedulePlan())
        self.assertFalse(report['saturated'])
        self.assertEqual(report['stop_reason'], 'iteration_budget')

    def test_pipeline_is_opt_in_and_serving_stays_forbidden(self):
        from tplmachine.research.pipeline import candidate_jobs
        c = contract(); q = {'query_id': digest(c), 'contract': c, 'fixture_sha256': 'fixture'}
        with tempfile.TemporaryDirectory() as d:
            legacy = candidate_jobs(q, d, 8, 'version')
            expanded = candidate_jobs(q, d, 8, 'version', search='mlp_egraph')
            self.assertEqual(len(legacy), 6)
            self.assertEqual(len(expanded), 8)
            self.assertEqual({j['candidate_id'] for j in legacy},
                             {j['candidate_id'] for j in expanded if j['plan']['split'] != 4})
            with self.assertRaises(InputError): candidate_jobs(q, d, 8, search='bad')

    def test_timing_noise_cannot_promote_the_same_implementation(self):
        from tests.validate_mlp_egraph import adoption
        fresh = {'status': 'passed', 'deployment_gate': {'stable_measurements': True},
                 'whole_model_latency_reduction': .20,
                 'cases': [{'name': 'selected', 'candidate_id': 'old'}]}
        self.assertFalse(adoption('old', 'old', fresh, []))
        self.assertFalse(adoption('old', 'new', fresh, []))
        fresh['cases'][0]['candidate_id'] = 'new'
        self.assertTrue(adoption('old', 'new', fresh, []))
        self.assertFalse(adoption('old', 'new', fresh, ['failed_validation']))

    def test_cli_drains_owned_work_and_resumes_even_on_failure(self):
        from tests.validate_mlp_egraph import main
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                root = Path(directory); state = root/'state.json'
                state.write_text(json.dumps({'active': str(root/'wave')}))
                events = []
                @contextlib.contextmanager
                def pause(job):
                    events.append('pause')
                    try: yield {'paused': True}
                    finally: events.append('resume')
                def execute(*args):
                    self.assertEqual(events, ['pause', 'drain'])
                    if fail: raise RuntimeError('test failure')
                    return {'status': 'passed'}
                argv = ['runner', '--output', str(root/'output'), '--retained', str(root/'retained'),
                        '--background-job', str(root/'job'), '--background-state', str(state)]
                with patch('sys.argv', argv), patch('tplmachine.research.isolation.pause_background', pause), \
                     patch('tplmachine.research.jobs.wait', side_effect=lambda _: events.append('drain')), \
                     patch('tests.validate_mlp_egraph.run', execute), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(main(), 1 if fail else 0)
                self.assertEqual(events, ['pause', 'drain', 'resume'])
