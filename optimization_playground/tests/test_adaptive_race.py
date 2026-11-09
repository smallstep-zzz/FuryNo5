"""Synthetic control-flow checks only; these are not NPU performance evidence."""
from collections import Counter
import unittest

from optimization_playground.adaptive_race import exact_key, race


class AdaptiveRace(unittest.TestCase):
    def test_exact_unsupported_result_is_not_compiled_again(self):
        context={'contract':{'shape':[1,2,3]},'environment':{'sdk':'x'}}
        base={'id':'base','mechanism':'public','source':'a'};key=exact_key(context,base)
        incumbent={'candidate':base,'key':key,'gate':{'status':'passed','key':key,'numerical_ok':True,'npu_verified':True,'evidence_kind':'fresh_hardware'}}
        other={'id':'other','mechanism':'public','source':'b'};cache={};calls=[]
        def evaluate(stage,candidate,state,remaining):
            if stage=='compile':calls.append(stage);return {'status':'failed','kind':'unsupported','deterministic':True}
            return {'status':'passed'}
        for _ in range(2):
            r=race([other],incumbent,context,evaluate,budget_s=2,cache=cache)
            self.assertEqual(r['candidates'][0]['reason'],'known_unsupported')
        self.assertEqual(calls,['compile'])

    def test_synthetic_evidence_cache_and_exploration_boundaries(self):
        context = {'contract': {'abi': 'fixture-v1', 'input_binding': 'fixed'},
                   'environment': {'sdk': 'fixture', 'protocol': 'paired-v1'}}
        baseline = {'id': 'base', 'mechanism': 'existing', 'source': 'base-v1'}
        incumbent = {'candidate': baseline, 'key': exact_key(context, baseline)}
        # Simulated receipts exercise the attestation contract, not real hardware.
        def gate(key):
            return {'status': 'passed', 'key': key, 'numerical_ok': True,
                    'npu_verified': True, 'evidence_kind': 'fresh_hardware'}
        incumbent['gate'] = gate(incumbent['key'])
        candidates = [{'id': name, 'mechanism': 'new' if name == 'fast' else 'existing',
                       'source': name + '-v1'} for name in ('slow', 'uncertain', 'no_trace', 'fast')]
        calls = Counter()

        def evaluate(stage, candidate, state, remaining_s):
            name = candidate['id']
            calls[stage, name] += 1
            if stage == 'gate':
                result = gate(state['key'])
                if name == 'no_trace':
                    result['evidence_kind'] = 'simulated'
                return result
            if stage == 'estimate':
                # Even a very high cost hint cannot suppress the exploration probe.
                return {'status': 'passed', 'predicted_gain': -1 if name == 'fast' else 1,
                        'expected_cost_s': 1e9 if name == 'fast' else .1, 'cost_s': .001}
            if stage == 'measure':
                n = state['requested_pairs']
                ratios = [.8] if name == 'fast' else ([.7, 1.3] if name == 'uncertain' else [1.1])
                return {'status': 'passed', 'key': state['key'],
                        'incumbent_key': state['incumbent']['key'],
                        'evidence_kind': 'fresh_hardware', 'cost_s': .1,
                        'paired_ns': [[100, 100 * ratios[i % len(ratios)]] for i in range(n)]}
            return {'status': 'passed', 'cost_s': .01}

        cache = {}
        result = race(candidates + [candidates[0]], incumbent, context, evaluate,
                      budget_s=10, cache=cache)
        states = {r['candidate']['id']: r['status'] for r in result['candidates']}
        self.assertEqual(states, {'slow': 'rejected', 'uncertain': 'pending',
                                  'no_trace': 'pending', 'fast': 'winner'})
        self.assertEqual(result['winner']['candidate']['id'], 'fast')
        self.assertFalse(result['runtime_promotion'])
        self.assertEqual(calls['compile', 'slow'], 1)
        first_measures = calls['measure', 'fast']
        result2 = race(candidates, incumbent, context, evaluate, budget_s=10, cache=cache)
        self.assertGreater(result2['cache_hits'], 0)
        self.assertEqual(calls['compile', 'slow'], 1)
        self.assertEqual(calls['gate', 'fast'], 2)
        self.assertEqual(calls['measure', 'fast'], first_measures * 2)
        changed = dict(context, environment={'sdk': 'other', 'protocol': 'paired-v1'})
        self.assertNotEqual(exact_key(changed, candidates[0]), exact_key(context, candidates[0]))
        with self.assertRaises(ValueError):
            race(candidates, incumbent, changed, evaluate, budget_s=10, cache=cache)

        # Preserve one different-mechanism opportunity under a tight budget.
        compile_names = []
        def bounded(stage, candidate, state, remaining_s):
            required = 5 if stage == 'compile' and candidate['id'] == 'slow' else .1
            if required > remaining_s:
                return {'status': 'pending', 'reason': 'insufficient_budget'}
            if stage == 'compile':
                compile_names.append(candidate['id'])
            receipt = evaluate(stage, candidate, state, remaining_s)
            return dict(receipt, cost_s=required)
        race([candidates[0], candidates[-1]], incumbent, context, bounded, budget_s=6)
        self.assertIn('fast', compile_names)


if __name__ == '__main__':
    unittest.main()
