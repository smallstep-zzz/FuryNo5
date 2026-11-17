import unittest

from tplmachine.merging.maxmerge import localize, plan_groups, window_signature
from tplmachine.merging.plan import boundary, live_steps


def plan_of(steps, params=('w',), outputs=('y',)):
    tensors = {n: {'kind': 'parameter'} for n in params}
    return {'tensors': tensors, 'entries': {'forward': {'steps': steps, 'outputs': list(outputs)}}}


class PlanTests(unittest.TestCase):
    def test_weight_only_steps_fold_and_boundary_keeps_consumed_outputs(self):
        steps = [{'kernel': 'pad', 'inputs': ['w'], 'outputs': ['wp']},
                 {'kernel': 'a', 'inputs': ['x', 'wp'], 'outputs': ['h']},
                 {'kernel': 'b', 'inputs': ['h'], 'outputs': ['t']},
                 {'kernel': 'c', 'inputs': ['t', 'h'], 'outputs': ['y']}]
        plan = plan_of(steps)
        live = live_steps(plan)
        self.assertEqual([s['kernel'] for s in live], ['a', 'b', 'c'])
        group, inputs, outputs = boundary(plan, live, 0, 2)
        self.assertEqual(inputs, ['x', 'wp'])
        self.assertEqual(outputs, ['h', 't'])  # both read by the later step


class PlannerTests(unittest.TestCase):
    def test_cuts_each_conflict_once_and_respects_cap(self):
        groups = plan_groups(0, 20, 8, [(2, 3), (10, 14)], set())
        # (10, 14) is already split by the cut at 11, so the next group may hold 14.
        self.assertEqual(groups, [(0, 3), (3, 11), (11, 19), (19, 20)])
        for s, t in [(2, 3), (10, 14)]:
            self.assertFalse(any(a <= s and t < b for a, b in groups))
        self.assertTrue(all(b - a <= 8 for a, b in groups))

    def test_solo_step_stands_alone(self):
        self.assertEqual(plan_groups(0, 6, 8, [], {3}), [(0, 3), (3, 4), (4, 6)])

    def test_localize_finds_minimal_window(self):
        bad = (5, 9)  # steps 5 and 9 cannot share a group
        calls = []

        def compiles(s, e):
            calls.append((s, e))
            return not (s <= bad[0] and bad[1] < e)
        self.assertEqual(localize(compiles, 0, 32), (5, 10))
        self.assertLess(len(calls), 16)

    def test_localize_reports_uncompilable_single_step(self):
        self.assertEqual(localize(lambda s, e: not (s <= 4 < e), 4, 12), (4, 5))


class SignatureTests(unittest.TestCase):
    def test_identical_windows_share_a_signature_regardless_of_names(self):
        live = [{'kernel': 'k', 'inputs': ['a'], 'outputs': ['b']}, {'kernel': 'k2', 'inputs': ['b', 'a'], 'outputs': ['c']},
                {'kernel': 'k', 'inputs': ['p'], 'outputs': ['q']}, {'kernel': 'k2', 'inputs': ['q', 'p'], 'outputs': ['r']},
                {'kernel': 'k', 'inputs': ['p'], 'outputs': ['s']}, {'kernel': 'k2', 'inputs': ['p', 's'], 'outputs': ['t']}]
        khash = [s['kernel'] for s in live]
        self.assertEqual(window_signature(live, khash, 0, 2), window_signature(live, khash, 2, 4))
        self.assertNotEqual(window_signature(live, khash, 0, 2), window_signature(live, khash, 4, 6))  # wiring differs


if __name__ == '__main__':
    unittest.main()
