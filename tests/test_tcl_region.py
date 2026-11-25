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
    def test_sigmoid_gate_preserves_intermediate_dtype_and_liveout(self):
        for dtype in ('bfloat16', 'float32'):
            region = {'tensors': {k: dict(spec([1, 3, 5, 7]), dtype=dtype) for k in 'xsya'},
                      'inputs': ['x'], 'outputs': ['s', 'a'], 'nodes': [
                          {'op': 'sigmoid', 'inputs': ['x'], 'output': 's'},
                          {'op': 'mul', 'inputs': ['x', 's'], 'output': 'y'},
                          {'op': 'add', 'inputs': ['y', 'x'], 'output': 'a'}]}
            source = emit_region(region).dsl
            self.assertEqual(source.count('write.to('), 3)
            self.assertIn('ve.exec(f1.0 / %3)', source)
            self.assertIn('ve.exec(%0 * %1)', source)
            self.assertIn('write.to([A4]/' + ('bf16' if dtype == 'bfloat16' else 'f32') + ')', source)
            wrong = copy.deepcopy(region)
            wrong['tensors']['s']['dtype'] = 'float32' if dtype == 'bfloat16' else 'bfloat16'
            with self.assertRaises(ValueError):
                emit_region(wrong)

    def test_gated_linear_shares_the_token_axis_and_keeps_bf16_boundaries(self):
        shapes = {'x': [1, 4, 8], 'up': [12, 8], 'gate': [1, 4, 12], 'down': [8, 12],
                  'u': [1, 4, 12], 'p': [1, 4, 12], 'y': [1, 4, 8]}
        region = {'tensors': {name: spec(shape) for name, shape in shapes.items()},
                  'inputs': ['x', 'up', 'gate', 'down'], 'outputs': ['y'], 'nodes': [
                      {'op': 'linear', 'inputs': ['x', 'up'], 'output': 'u'},
                      {'op': 'mul', 'inputs': ['gate', 'u'], 'output': 'p'},
                      {'op': 'linear', 'inputs': ['p', 'down'], 'output': 'y'},
                  ]}
        source = emit_region(region).dsl
        self.assertIn('p0: [B,R,H]/bf16', source)
        self.assertIn('gated: [B,R,I]/bf16 = tk.Interleaving(', source)
        self.assertIn('%0 = read(p2)\n        %1 = read(projected)', source)
        self.assertIn('result: [B,R,O]/bf16 = tk.EinsumByDpe(', source)
        self.assertEqual(source.count('write.to('), 3)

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
