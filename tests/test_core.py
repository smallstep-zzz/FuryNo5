import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

from tplmachine.io import InputError, read_json, write_json, digest
from tplmachine.ir import Program, Profile
from tplmachine.validate import validate
from tplmachine.simulate import Task, Event, simulate, run_tasks, verify_events, banks_touched
from tplmachine.search import tune
from tplmachine.calibration import fit, predict, validate_model
from tplmachine.oracle import compare
from tplmachine.adapters import inspect_schedule, compile_command, capture
from tplmachine.integrations import chunked_linear_trials, export_sidecar
from tplmachine.store import ResultStore

ROOT = Path(__file__).resolve().parents[1]

def fixture():
    return read_json(ROOT / 'examples/placement.json'), read_json(ROOT / 'examples/synthetic_profile.json')


class IRTests(unittest.TestCase):
    def test_roundtrip(self):
        p, m = fixture()
        a = Program.parse(p)
        self.assertEqual(a.fingerprint, Program.parse(a.to_dict()).fingerprint)
        self.assertTrue(validate(a, Profile.parse(m)).valid)

    def test_unknown_field(self):
        p, _ = fixture()
        p['ignore_this'] = 4
        with self.assertRaises(InputError): Program.parse(p)

    def test_unknown_format(self):
        p, _ = fixture()
        p['schema'] = 'raw-furiosa-vISA'
        with self.assertRaises(InputError): Program.parse(p)

    def test_nonfinite(self):
        p, _ = fixture()
        p['operations'][0]['work'] = math.inf
        with self.assertRaises(InputError): Program.parse(p)

    def test_bool_is_not_integer(self):
        p, _ = fixture()
        p['buffers'][0]['offset'] = True
        with self.assertRaises(InputError): Program.parse(p)

    def test_insufficient_allocation(self):
        p, _ = fixture()
        p['buffers'][0]['allocation_bytes'] = 4
        with self.assertRaises(InputError): Program.parse(p)

    def test_duplicate_ids(self):
        p, _ = fixture()
        p['operations'][1]['id'] = p['operations'][0]['id']
        with self.assertRaises(InputError): Program.parse(p)

    def test_duplicate_json_keys(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.json'
            path.write_text('{"x":1,"x":2}')
            with self.assertRaises(InputError): read_json(path)
            path.write_text('{"x":NaN}')
            with self.assertRaises(InputError): read_json(path)

    def test_profile_bad_resource(self):
        _, m = fixture()
        m['costs']['tensor_relu']['resources'] = {'tensor': 2}
        with self.assertRaises(InputError): Profile.parse(m)

    def test_profile_reserved_namespace(self):
        _, m = fixture()
        m['resources']['bank:custom'] = 1
        with self.assertRaises(InputError): Profile.parse(m)


class ValidationTests(unittest.TestCase):
    def check(self, mutate):
        p, m = fixture()
        mutate(p, m)
        return validate(Program.parse(p), Profile.parse(m))

    def test_shape_rule(self):
        r = self.check(lambda p, m: p['buffers'][1].update(shape=[8]))
        self.assertIn('SHAPE', [x.code for x in r.issues])

    def test_dtype_rule(self):
        r = self.check(lambda p, m: p['buffers'][1].update(dtype='float16'))
        self.assertIn('DTYPE', [x.code for x in r.issues])

    def test_local_capacity_not_global(self):
        r = self.check(lambda p, m: p['buffers'][2].update(offset=512))
        self.assertIn('CAPACITY', [x.code for x in r.issues])

    def test_alignment(self):
        r = self.check(lambda p, m: p['buffers'][2].update(offset=129))
        self.assertIn('ALIGNMENT', [x.code for x in r.issues])

    def test_overlap_rejected(self):
        r = self.check(lambda p, m: p['buffers'][2].update(offset=0))
        self.assertIn('LIVE_ALIAS', [x.code for x in r.issues])

    def test_region_access_not_inferred(self):
        r = self.check(lambda p, m: p['buffers'][2].update(region='spm.pe1'))
        self.assertIn('LOCALITY', [x.code for x in r.issues])

    def test_uninitialized(self):
        r = self.check(lambda p, m: p['buffers'][0].update(initialized=False))
        self.assertIn('UNINITIALIZED', [x.code for x in r.issues])

    def test_cycle(self):
        def mutate(p, m):
            p['operations'][0]['deps'] = ['relu_b']
            p['operations'][1]['deps'] = ['relu_a']
        self.assertIn('CYCLE', [x.code for x in self.check(mutate).issues])

    def test_hazard(self):
        def mutate(p, m):
            p['operations'][1]['reads'] = ['out_a']
            p['buffers'][2]['output'] = True
        self.assertIn('UNORDERED_HAZARD', [x.code for x in self.check(mutate).issues])

    def test_unknown_cost_never_free(self):
        r = self.check(lambda p, m: p['operations'][0].update(cost_key='unknown'))
        self.assertIn('UNKNOWN_COST', [x.code for x in r.issues])
        with self.assertRaises(InputError): r.require()

    def test_target_mismatch(self):
        self.assertFalse(self.check(lambda p, m: p.update(target='rngd-real')).valid)

    def test_safe_temporal_reuse(self):
        p, m = fixture()
        # a is consumed by op0; a is not a persisted output. out_b begins at op1.
        p['operations'][1]['deps'] = ['relu_a']
        p['buffers'][3]['offset'] = 0
        self.assertTrue(validate(Program.parse(p), Profile.parse(m)).valid)

    def test_output_lifetime_prevents_reuse(self):
        p, m = fixture()
        p['operations'][1]['deps'] = ['relu_a']
        p['buffers'][3]['offset'] = 64  # out_a persists until graph completion
        self.assertFalse(validate(Program.parse(p), Profile.parse(m)).valid)

    def test_context_order_adds_dependencies(self):
        p, m = fixture()
        p['operations'][1]['context'] = 'main'
        r = validate(Program.parse(p), Profile.parse(m))
        self.assertTrue(r.valid)
        self.assertEqual(r.dependencies[1], {0})


class SimulatorTests(unittest.TestCase):
    def test_independent_overlap(self):
        tasks = [Task('a', 10, (), {'a': 1}, 0), Task('b', 20, (), {'b': 1}, 0)]
        e = run_tasks(tasks, {'a': 1, 'b': 1})
        self.assertEqual(max(x.end for x in e), 20)
        verify_events(tasks, {'a': 1, 'b': 1}, e)

    def test_shared_resource(self):
        tasks = [Task('a', 10, (), {'a': 1}, 0), Task('b', 20, (), {'a': 1}, 0)]
        self.assertEqual(max(x.end for x in run_tasks(tasks, {'a': 1})), 30)

    def test_dag_not_source_order(self):
        tasks = [Task('a', 10, (1,), {'a': 1}, 0), Task('b', 20, (), {'b': 1}, 0)]
        e = run_tasks(tasks, {'a': 1, 'b': 1})
        self.assertEqual(e[0].start, 20)

    def test_banks_wrap_and_cover(self):
        self.assertEqual(banks_touched(192, 128, 4, 64), (0, 3))
        self.assertEqual(banks_touched(0, 4096, 4, 64), (0, 1, 2, 3))

    def test_synthetic_placement_cost(self):
        p, m = fixture()
        a = simulate(Program.parse(p), Profile.parse(m))
        p['buffers'][2]['offset'], p['buffers'][3]['offset'] = 128, 192
        b = simulate(Program.parse(p), Profile.parse(m))
        self.assertEqual(a['makespan'], 40)
        self.assertEqual(b['makespan'], 20)
        self.assertFalse(b['hardware_measured'])
        self.assertEqual(b['evidence'], 'synthetic')

    def test_reject_forged_native_schedule(self):
        task = [Task('a', 10, (), {'a': 1}, 0)]
        with self.assertRaises(InputError): verify_events(task, {'a': 1}, [Event(0, 0, 1)])
        with self.assertRaises(InputError): verify_events(task, {'a': 1}, [])

    def test_random_dags_capacity_and_determinism(self):
        rng = random.Random(29)
        for _ in range(200):
            tasks = [Task(str(i), rng.randint(1, 20), tuple(j for j in range(i) if rng.random() < .2),
                          {rng.choice(['x', 'y']): 1}, 0) for i in range(20)]
            capacities = {'x': 2, 'y': 1}
            for strategy in ('source', 'critical'):
                result = run_tasks(tasks, capacities, strategy)
                verify_events(tasks, capacities, result)
                self.assertEqual(result, run_tasks(tasks, capacities, strategy))

    def test_cycle_and_bad_demands(self):
        with self.assertRaises(InputError): run_tasks([Task('a', 1, (0,), {}, 0)], {})
        with self.assertRaises(InputError): run_tasks([Task('a', 1, (), {'x': 2}, 0)], {'x': 1})

    @unittest.skipUnless(os.environ.get('TPLMACHINE_NATIVE'), 'Rust executable not provided in this environment')
    def test_native_differential(self):
        from tplmachine.native import run_native
        rng = random.Random(73)
        for _ in range(100):
            tasks = [Task(str(i), rng.randint(1, 100), tuple(j for j in range(i) if rng.random() < .15),
                          {rng.choice(['x', 'y']): 1}, 0) for i in range(20)]
            for strategy in ('source', 'critical'):
                py = run_tasks(tasks, {'x': 2, 'y': 1}, strategy)
                rs = run_native(tasks, {'x': 2, 'y': 1}, strategy, os.environ['TPLMACHINE_NATIVE'])
                verify_events(tasks, {'x': 2, 'y': 1}, rs)
                self.assertEqual(py, rs)


class SearchTests(unittest.TestCase):
    def test_search_and_rejections(self):
        p, m = fixture()
        result = tune(Program.parse(p), Profile.parse(m), read_json(ROOT / 'examples/placement_space.json'))
        self.assertEqual(result['best']['prediction']['makespan'], 20)
        self.assertTrue(result['rejected_placements'])
        self.assertFalse(result['best']['deployable'])

    def test_budget(self):
        p, m = fixture()
        with self.assertRaises(InputError): tune(Program.parse(p), Profile.parse(m), read_json(ROOT / 'examples/placement_space.json'), max_candidates=1)

    def test_unknown_buffer(self):
        p, m = fixture()
        with self.assertRaises(InputError): tune(Program.parse(p), Profile.parse(m), {'schema': 'tplmachine.placement-space.v1', 'offsets': {'missing': [0]}})


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_json(ROOT / 'examples/synthetic_measurements.json')
        cls.model = fit(cls.rows, allow_synthetic=True)

    def test_improves_synthetic_heldout(self):
        self.assertLess(self.model['heldout']['model_mape'], self.model['heldout']['baseline_mape'])
        self.assertEqual(self.model['source'], 'synthetic')

    def test_disjoint_groups(self):
        parts = self.model['partition']
        self.assertFalse(set(parts['train']) & set(parts['calibration']))
        self.assertFalse(set(parts['train']) & set(parts['test']))
        self.assertFalse(set(parts['calibration']) & set(parts['test']))

    def test_synthetic_opt_in(self):
        with self.assertRaises(InputError): fit(self.rows)

    def test_prediction_not_a_label(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['source'] = 'compiler_estimate'
        with self.assertRaises(InputError): fit(rows, allow_synthetic=True)

    def test_mixed_environment(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['environment']['sdk'] = 'changed'
        with self.assertRaises(InputError): fit(rows, allow_synthetic=True)

    def test_program_leakage(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['program_hash'] = rows[1]['program_hash']
        with self.assertRaises(InputError): fit(rows, allow_synthetic=True)

    def test_bad_target(self):
        rows = copy.deepcopy(self.rows)
        rows[0]['measured'] = 0
        with self.assertRaises(InputError): fit(rows, allow_synthetic=True)

    def test_prediction_and_ood(self):
        r = {**self.rows[40], 'makespan': self.rows[40]['predicted']}
        good = predict(self.model, r)
        self.assertTrue(good['usable_for_ranking'])
        self.assertFalse(good['safety_authority'])
        r['total_work'] = 1e15
        bad = predict(self.model, r)
        self.assertFalse(bad['usable_for_ranking'])
        self.assertIsNone(bad['prediction_interval'])

    def test_drift_refused(self):
        r = {**self.rows[40], 'makespan': 100, 'profile_hash': 'other'}
        with self.assertRaises(InputError): predict(self.model, r)

    def test_malformed_model(self):
        model = copy.deepcopy(self.model)
        model['coefficients'] = [math.nan] * 5
        with self.assertRaises(InputError): validate_model(model)


class BoundariesTests(unittest.TestCase):
    def test_oracle(self):
        expected = read_json(ROOT / 'examples/expected.json')
        self.assertTrue(compare(expected, expected)['passed'])
        actual = copy.deepcopy(expected)
        actual['result']['values'][2] = 9
        result = compare(expected, actual)
        self.assertFalse(result['passed'])
        self.assertFalse(result['learned_override_allowed'])
        actual['result']['values'][2] = math.nan
        self.assertFalse(compare(expected, actual)['passed'])

    def test_oracle_shape_and_negative_tolerance(self):
        expected = read_json(ROOT / 'examples/expected.json')
        actual = copy.deepcopy(expected)
        actual['result']['shape'] = [1, 3]
        self.assertFalse(compare(expected, actual)['passed'])
        with self.assertRaises(InputError): compare(expected, expected, atol=-1)

    def test_timeline_no_rescheduling(self):
        result = inspect_schedule(read_json(ROOT / 'examples/timeline.json'), read_json(ROOT / 'examples/timeline_mapping.json'))
        self.assertEqual(result['span'], 12)
        self.assertFalse(result['rescheduling_allowed'])

    def test_unknown_vendor_format_rejected(self):
        with self.assertRaises(InputError): inspect_schedule({'visa': 'unknown'}, read_json(ROOT / 'examples/timeline_mapping.json'))

    def test_compiler_command_no_shell(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'Cargo.toml').write_text('')
            _, _, command = compile_command(d, 'module::kernel', Path(d) / 'out')
            self.assertIn('--dump-schedule', command)
            self.assertIn('--dump-visa', command)
            with self.assertRaises(InputError): compile_command(d, 'x; rm -rf /', Path(d) / 'out')
            with self.assertRaises(InputError): capture(d, 'kernel', Path(d) / 'out')

    def test_fha_trials(self):
        r = chunked_linear_trials(100, 513, 1, [256, 512])
        self.assertEqual(r['trials'][0]['padded_output_features'], 768)
        self.assertFalse(r['compile_or_run_invoked'])

    def test_sidecar_advisory_only(self):
        p, m = fixture()
        r = export_sidecar(simulate(Program.parse(p), Profile.parse(m)), 'a' * 64)
        self.assertFalse(r['deployable'])
        self.assertFalse(r['package_modified'])
        self.assertEqual(r['runtime_action'], 'none')

    def test_store_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            with ResultStore(Path(d) / 'cache.db') as store:
                store.put('x', {'answer': 1})
                store.put('x', {'answer': 1})
                self.assertEqual(store.get('x'), {'answer': 1})
                with self.assertRaises(InputError): store.put('x', {'answer': 2})
                self.assertIsNone(store.get('missing'))

    def test_cli_cannot_overwrite_artifact(self):
        from tplmachine.cli import main
        with tempfile.TemporaryDirectory() as d:
            artifact = Path(d) / 'model.fxbex'
            artifact.write_bytes(b'not-a-real-package-but-preserve-me')
            original = artifact.read_bytes()
            result = main(['fxbex-sidecar', 'missing-prediction.json', '--artifact', str(artifact), '-o', str(artifact)])
            self.assertEqual(result, 2)
            self.assertEqual(artifact.read_bytes(), original)

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            commands = [
                ['validate', 'examples/placement.json', '--profile', 'examples/synthetic_profile.json'],
                ['simulate', 'examples/placement.json', '--profile', 'examples/synthetic_profile.json', '-o', d + '/result.json'],
                ['tune', 'examples/placement.json', '--profile', 'examples/synthetic_profile.json', '--space', 'examples/placement_space.json', '-o', d + '/tune.json'],
                ['fit', 'examples/synthetic_measurements.json', '--allow-synthetic', '-o', d + '/model.json'],
                ['compare', 'examples/expected.json', 'examples/actual.json'],
                ['inspect-schedule', 'examples/timeline.json', '--mapping', 'examples/timeline_mapping.json'],
                ['fha-trials', '--in-features', '128', '--out-features', '513', '--tokens', '1', '--chunks', '256', '512'],
                ['fxbex-sidecar', d + '/result.json', '--artifact', 'examples/placement.json', '-o', d + '/sidecar.json'],
            ]
            for command in commands:
                result = subprocess.run([sys.executable, '-S', '-m', 'tplmachine', *command], cwd=ROOT, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(read_json(d + '/sidecar.json')['deployable'])

if __name__ == '__main__':
    unittest.main()
