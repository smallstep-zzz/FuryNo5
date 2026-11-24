"""Offline contract tests; SDK EDF/NPU qualification is a separate gate."""
import copy
import unittest
from math import prod
from tplmachine.tcl_region import emit_region


def spec(shape):
    return {'shape': list(shape), 'dtype': 'bfloat16',
            'stride': [prod(shape[i+1:]) for i in range(len(shape))]}


def residual():
    return {'tensors': {'x': spec([4, 8]), 'w': spec([8, 8]), 'b': spec([8]),
                        'a': spec([4, 8]), 'y': spec([4, 8]), 'z': spec([4, 8])},
            'inputs': ['x', 'w', 'b'], 'nodes': [
                {'op': 'linear', 'inputs': ['x', 'w', 'b'], 'output': 'a'},
                {'op': 'relu', 'inputs': ['a'], 'output': 'y'},
                {'op': 'add', 'inputs': ['x', 'y'], 'output': 'z'}], 'outputs': ['z']}


class TypedRegion(unittest.TestCase):
    def test_residual_uses_distinct_axes_and_bf16_boundaries(self):
        program = emit_region(residual())
        self.assertEqual(program.input_ids, ('x', 'w', 'b'))
        self.assertEqual(program.intermediate_bytes, 3 * 4 * 8 * 2)
        self.assertEqual(program.dsl.count('write.to('), 3)
        self.assertIn('reshape(p0)', program.dsl)
        self.assertIn('A5=4, A6=8, A7=8', program.dsl)
        self.assertIn('dpe.exec(%0,%1 -> [A5, A6])', program.dsl)
        self.assertIn('r0: [A5, A7]/bf16 = reshape(p0)', program.dsl)
        self.assertIn('r1: [A6, A7]/bf16 = reshape(p1)', program.dsl)
        self.assertEqual(program, emit_region(copy.deepcopy(residual())))

    def test_bmm_and_multiple_liveouts(self):
        region = {'tensors': {'x': spec([2, 4, 8]), 'w': spec([2, 8, 6]),
                              'a': spec([2, 4, 6]), 'y': spec([2, 4, 6])},
                  'inputs': ['x', 'w'], 'nodes': [
                      {'op': 'bmm', 'inputs': ['x', 'w'], 'output': 'a'},
                      {'op': 'relu', 'inputs': ['a'], 'output': 'y'}], 'outputs': ['a', 'y']}
        program = emit_region(region)
        self.assertIn('return v0, v1', program.dsl)
        self.assertIn(']/bf16, [', program.dsl)
        changed = copy.deepcopy(region)
        changed['outputs'].reverse()
        self.assertNotEqual(program.semantic_digest, emit_region(changed).semantic_digest)

    def test_rank_four_pointwise_keeps_public_shape_and_flattens_execution(self):
        shape = [1, 3, 5, 7]
        region = {'tensors': {k: dict(spec(shape), dtype='float32') for k in 'xyab'},
                  'inputs': ['x', 'y'], 'nodes': [
                      {'op': 'mul', 'inputs': ['x', 'y'], 'output': 'a'},
                      {'op': 'sub', 'inputs': ['a', 'x'], 'output': 'b'},
                  ], 'outputs': ['b']}
        program = emit_region(region)
        self.assertEqual(program.intermediate_bytes, 2 * 105 * 4)
        self.assertIn('p0: [A0, A1, A2, A3]/f32', program.dsl)
        self.assertEqual(program.dsl.count('write.to('), 2)
        self.assertIn('write.to([A8]/f32)', program.dsl)
        self.assertIn('reshape(v1)', program.dsl)

    def test_digest_reuses_semantics_without_fx_or_model_names(self):
        region = residual()
        renamed = {k: 'a different layer / ' + k for k in region['tensors']}
        other = {'tensors': {renamed[k]: v for k, v in region['tensors'].items()},
                 'inputs': [renamed[k] for k in region['inputs']],
                 'nodes': [{'op': n['op'], 'inputs': [renamed[k] for k in n['inputs']],
                            'output': renamed[n['output']]} for n in region['nodes']],
                 'outputs': [renamed[k] for k in region['outputs']]}
        self.assertEqual(emit_region(region).semantic_digest, emit_region(other).semantic_digest)
        self.assertNotIn('a different layer', emit_region(other).dsl)

    def test_rejects_invalid_semantics_dataflow_and_limits(self):
        mutations = [lambda r: r['nodes'][0].update(op='eval'),
                     lambda r: r['nodes'][0].update(inputs=['a', 'w']),
                     lambda r: r['nodes'][0].update(output='x'),
                     lambda r: r['tensors']['x'].update(stride=[1, 4]),
                     lambda r: r['tensors']['x'].update(dtype='float32'),
                     lambda r: r['tensors']['w'].update(shape=[7, 8], stride=[8, 1]),
                     lambda r: r['nodes'][0].update(alpha=2),
                     lambda r: r.update(outputs=['x']),
                     lambda r: r['inputs'].append('x')]
        for mutate in mutations:
            value = residual()
            mutate(value)
            with self.subTest(region=value), self.assertRaises(ValueError):
                emit_region(value)
        for limits in ({'max_ops': 2}, {'max_abi': 3}, {'max_intermediate_bytes': 1}):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                emit_region(residual(), **limits)


if __name__ == '__main__':
    unittest.main()
