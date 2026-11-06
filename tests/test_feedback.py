import unittest
from tplmachine.feedback import select_measured
from tplmachine.integrations import padded_linear_trials
from tplmachine.io import digest, InputError


class Feedback(unittest.TestCase):
    def test_selection_is_scoped_gated_and_not_deployable(self):
        trials = padded_linear_trials(4096, 4096)['trials']
        scope = {'sdk': 'test', 'shape': [1, 16, 4096]}
        def row(mode, duration):
            return dict(input_mode=mode, scope_sha256=digest(scope), exact_match=True,
                        npu_tasks=10, cpu_routes=0, unknown_graphs=0,
                        compiler_calls_during_measurement=0, samples_s=[duration]*5)
        a, b = row('materialized', 1), row('expanded_view', .8)
        result = select_measured(trials, [a,b], scope)
        self.assertEqual(result['selected'], 'expanded_view')
        self.assertFalse(result['deployable'])
        noisy=dict(b,samples_s=[.98]*5)
        self.assertEqual(select_measured(trials,[a,noisy],scope)['selected'],'materialized')
        for field, value in [('scope_sha256', 'old'), ('cpu_routes', 1),
                             ('npu_tasks', 0), ('samples_s', [float('nan')]*5),
                             ('compiler_calls_during_measurement', 1)]:
            invalid = dict(b, **{field:value})
            self.assertEqual(select_measured(trials, [a,invalid], scope)['selected'], 'materialized')
        self.assertEqual(select_measured(trials, [dict(a,samples_s=[1]*4), b], scope)['selected'], 'materialized')
        with self.assertRaises(InputError):
            select_measured(trials, [a,a], scope)
