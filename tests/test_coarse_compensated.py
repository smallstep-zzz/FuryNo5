"""CPU-only metadata and SDK source-emission checks; never compile or use NPU."""
import copy
import importlib.util
import re
import unittest
from hashlib import sha256

from tplmachine.coarse_compensated import emit_compensated_chain, plan_compensated_chain


def chain(stages=2):
    result = [
        {'input_shape': [1, 2, 7, 9], 'weight_shape': [3, 2, 3, 3],
         'padding': [1, 0], 'stride': [2, 1]},
        {'input_shape': [1, 3, 4, 7], 'weight_shape': [4, 3, 1, 1],
         'padding': 0, 'stride': 1},
    ]
    if stages == 3:
        result.append({'input_shape': [1, 4, 4, 7], 'weight_shape': [5, 4, 3, 3],
                       'padding': [0, 1], 'stride': [1, 2]})
    return result


class CompensatedAdmission(unittest.TestCase):
    def test_geometry_abi_and_memory_are_deterministic(self):
        plan = plan_compensated_chain(chain())
        self.assertEqual(plan.output_shape, (1, 4, 4, 7))
        self.assertEqual(plan.input_shapes, ((1, 2, 7, 9), (3, 2, 3, 3),
                                           (3, 2, 3, 3), (3,), (4, 3, 1, 1),
                                           (4, 3, 1, 1), (4,)))
        self.assertEqual(plan.written_tensor_bytes,
                         16 * 126 + 32 * 84 + 16 * 84 + 32 * 112)
        self.assertEqual(plan.logical_bytes, plan.written_tensor_bytes
                         + 4 * (126 + 54 * 2 + 3 + 12 * 2 + 4))
        self.assertEqual(plan, plan_compensated_chain(copy.deepcopy(chain())))
        self.assertEqual(plan, plan_compensated_chain(chain(), max_logical_bytes=plan.logical_bytes))
        self.assertEqual(plan_compensated_chain(chain(3)).output_shape, (1, 5, 2, 4))

    def test_rejects_nonstatic_or_unsupported_geometry(self):
        changes = [
            lambda s: s[0].update(input_shape=[True, 2, 7, 9]),
            lambda s: s[0].update(input_shape=[2, 2, 7, 9]),
            lambda s: s[0].update(input_shape=[1, 2, 0, 9]),
            lambda s: s[0].update(weight_shape=[3, 1, 3, 3]),
            lambda s: s[0].update(weight_shape=[3, 2, 3, 1]),
            lambda s: s[0].update(weight_shape=[3, 2, 5, 5]),
            lambda s: s[0].update(padding=[0, -1]),
            lambda s: s[0].update(stride=True),
            lambda s: s[0].update(stride=[1, 0]),
            lambda s: s[0].update(stride=[1, 1, 1]),
            lambda s: s[0].update(input_shape=[1, 2, 1, 1], padding=0),
            lambda s: s[1].update(input_shape=[1, 3, 7, 7]),
        ]
        for mutate in changes:
            stages = chain()
            mutate(stages)
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                plan_compensated_chain(stages)

    def test_rejects_branches_dtype_layout_and_unqualified_attributes(self):
        for key, value in (('groups', 2), ('dilation', 2), ('activation', False),
                           ('dtype', 'bfloat16'), ('stride_layout', [1, 2, 3, 4]),
                           ('outputs', ['intermediate', 'final']), ('model', 'anything')):
            stages = chain()
            stages[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                plan_compensated_chain(stages)
        for stages in (None, {}, [], chain()[:1], chain() * 2):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                plan_compensated_chain(stages)
        stages = chain()
        del stages[0]['padding']
        with self.assertRaises(ValueError):
            plan_compensated_chain(stages)

    def test_logical_memory_bound_is_hard_and_includes_weights(self):
        plan = plan_compensated_chain(chain())
        for limit in (0, -1, True, 1.5, (512 << 20) + 1, plan.logical_bytes - 1):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                plan_compensated_chain(chain(), max_logical_bytes=limit)
        stages = chain()
        stages[0]['weight_shape'][0] = 100_000_000
        stages[1]['input_shape'][1] = 100_000_000
        stages[1]['weight_shape'][1] = 100_000_000
        with self.assertRaisesRegex(ValueError, 'memory bound'):
            plan_compensated_chain(stages)


@unittest.skipUnless(importlib.util.find_spec('furiosa'), 'installed public SDK required for eDSL emission')
class CompensatedEmission(unittest.TestCase):
    def test_two_and_three_stages_emit_one_callable_root(self):
        for count in (2, 3):
            with self.subTest(stages=count):
                emitted = emit_compensated_chain(chain(count))
                source = emitted.dsl
                self.assertEqual(emitted.tcl_roots, 1)
                self.assertEqual(source.count(f'def compensated_chain{count}<'), 1)
                self.assertEqual(len(re.findall(r'^def ', source, re.M)), count + 1)
                self.assertEqual(source.count('dpe.exec('), count * 3)
                self.assertEqual(len(re.findall(r'write.to\([^\n]+/bf16\)', source)), count * 2)
                self.assertEqual(len(re.findall(r'write.to\([^\n]+/f32\)', source)), count * 11)
                self.assertEqual(emitted.sha256, sha256(source.encode()).hexdigest())
                self.assertEqual(emitted, emit_compensated_chain(copy.deepcopy(chain(count))))

    def test_source_retains_round_trips_association_and_producer_axes(self):
        source = emit_compensated_chain(chain()).dsl
        for token in ('high_bf16', 'high', 'residual', 'low_bf16', 'low',
                      'hh', 'hl', 'lh', 'pair', 'triple', 'biased', 'sig', 'activated'):
            self.assertRegex(source, rf'\b{token}:')
        self.assertRegex(source, r'read\(\s*high_bf16,\s*typecast_to=f32,?\s*\)')
        self.assertRegex(source, r'read\(\s*low_bf16,\s*typecast_to=f32,?\s*\)')
        # Native SDK same-family casts convert at fetch, not at the write.
        self.assertRegex(source, r'read\(\s*value,\s*typecast_to=bf16,?\s*\)')
        self.assertRegex(source, r'read\(\s*residual,\s*typecast_to=bf16,?\s*\)')
        for left, right in (('hh', 'hl'), ('pair', 'lh'), ('triple', 'bias')):
            self.assertIn(f'%0 = read({left})\n        %1 = read({right})', source)
        self.assertRegex(source, r'y0: \[N, K0, U0, V0\]/f32')
        self.assertRegex(source, r'y1: \[N, K1, U1, V1\]/f32')
        self.assertIn('return y1', source)
        self.assertNotIn('ve.sum', source)

    def test_repeated_shape_uses_one_helper_and_two_distinct_calls(self):
        stage = {'input_shape': [1, 32, 40, 40], 'weight_shape': [32, 32, 3, 3],
                 'padding': 1, 'stride': 1}
        emitted = emit_compensated_chain([stage, copy.deepcopy(stage)])
        self.assertEqual(emitted.tcl_roots, 1)
        self.assertEqual(len(re.findall(r'^def ', emitted.dsl, re.M)), 2)
        self.assertEqual(emitted.dsl.count('dpe.exec('), 3)
        self.assertIn('(x, wh0, wl0, b0, U0, V0)', emitted.dsl)
        self.assertIn('(y0, wh1, wl1, b1, U1, V1)', emitted.dsl)


if __name__ == '__main__':
    unittest.main()
