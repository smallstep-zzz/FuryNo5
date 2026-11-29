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


class RowAndBroadcastRegions(unittest.TestCase):
    """Softmax/Norm vocabulary: row reductions, broadcast/scalar pointwise, composite row ops."""

    def test_layer_norm_affine_then_softmax_is_one_region(self):
        region = {'tensors': {'x': spec([4, 64]), 'w': spec([64]), 'b': spec([64]), 'n': spec([4, 64]), 's': spec([4, 64])},
                  'inputs': ['x', 'w', 'b'], 'outputs': ['s'], 'nodes': [
                      {'op': 'layer_norm', 'inputs': ['x', 'w', 'b'], 'output': 'n', 'attrs': {'eps': 1e-5}},
                      {'op': 'softmax', 'inputs': ['n'], 'output': 's'}]}
        dsl = emit_region(region).dsl
        self.assertEqual(dsl.count('tk.ReduceByVe('), 2)
        self.assertIn('ve.exec(%6 + f1e-05)', dsl)
        self.assertIn('ve.exec(max_f t[', dsl)
        self.assertIn('broadcast_to=[', dsl)

    def test_rms_norm_scales_the_input_not_a_centered_value(self):
        region = {'tensors': {'x': spec([2, 3, 32]), 'w': spec([32]), 'y': spec([2, 3, 32])},
                  'inputs': ['x', 'w'], 'outputs': ['y'],
                  'nodes': [{'op': 'rms_norm', 'inputs': ['x', 'w'], 'output': 'y', 'attrs': {'eps': 1e-6}}]}
        dsl = emit_region(region).dsl
        self.assertIn('%4 = ve.exec(%0 * %0)', dsl)
        self.assertIn('%10 = ve.exec(%0 * %9)', dsl)

    def test_decomposed_norm_pieces_broadcast_rows_and_scalars(self):
        region = {'tensors': {'x': spec([2, 3, 32]), 'm': spec([2, 3, 1]), 'c': spec([2, 3, 32]), 'e': spec([2, 3, 32])},
                  'inputs': ['x'], 'outputs': ['e'], 'nodes': [
                      {'op': 'row_mean', 'inputs': ['x'], 'output': 'm'},
                      {'op': 'sub', 'inputs': ['x', 'm'], 'output': 'c'},
                      {'op': 'add', 'inputs': ['c'], 'output': 'e', 'attrs': {'scalar': 1e-6}}]}
        dsl = emit_region(region).dsl
        self.assertIn('%1 = ve.exec(%0 + f1e-06)', dsl)
        self.assertIn('= reshape(n0)', dsl)

    def test_bad_shapes_and_attributes_are_rejected(self):
        base = {'tensors': {'x': spec([4, 64]), 'y': spec([4, 64])}, 'inputs': ['x'], 'outputs': ['y']}
        for node in ({'op': 'layer_norm', 'inputs': ['x'], 'output': 'y'},                       # no eps
                     {'op': 'layer_norm', 'inputs': ['x'], 'output': 'y', 'attrs': {'eps': 0}},
                     {'op': 'softmax', 'inputs': ['x'], 'output': 'y', 'attrs': {'dim': 0}},
                     {'op': 'add', 'inputs': ['x'], 'output': 'y', 'attrs': {'scalar': float('inf')}},
                     {'op': 'row_sum', 'inputs': ['x'], 'output': 'y'}):                         # output not [4,1]
            with self.assertRaises(ValueError, msg=node):
                emit_region(dict(base, nodes=[node]))
        wrong = {'tensors': {'x': spec([4, 64]), 'v': spec([3]), 'y': spec([4, 64])}, 'inputs': ['x', 'v'],
                 'outputs': ['y'], 'nodes': [{'op': 'mul', 'inputs': ['x', 'v'], 'output': 'y'}]}
        with self.assertRaises(ValueError):
            emit_region(wrong)

    def test_cast_wrapped_bf16_norm_stays_in_one_region(self):
        f32 = lambda shape: dict(spec(shape), dtype='float32')
        region = {'tensors': {'x': spec([1, 8, 32]), 'h': f32([1, 8, 32]), 'm': f32([1, 8, 1]), 'c': f32([1, 8, 32]),
                              'y': spec([1, 8, 32])},
                  'inputs': ['x'], 'outputs': ['y'], 'nodes': [
                      {'op': 'cast', 'inputs': ['x'], 'output': 'h', 'attrs': {'dtype': 'float32'}},
                      {'op': 'row_mean', 'inputs': ['h'], 'output': 'm'},
                      {'op': 'sub', 'inputs': ['h', 'm'], 'output': 'c'},
                      {'op': 'cast', 'inputs': ['c'], 'output': 'y', 'attrs': {'dtype': 'bfloat16'}}]}
        dsl = emit_region(region).dsl
        self.assertIn('write.to([A3, A4, A5]/f32)', dsl)
        wrong = copy.deepcopy(region)
        wrong['nodes'][0]['attrs'] = {'dtype': 'bfloat16'}  # declared output is FP32
        with self.assertRaises(ValueError):
            emit_region(wrong)

    def test_plan_groups_map_to_region_ops(self):
        from tplmachine.tcl_region import _region_attrs, eligible_group
        s = spec([4, 64])
        softmax = {'kind': 'softmax', 'softmax': {'dim': -1, 'half_to_float': False}, 'specs': [s]}
        mean = {'kind': 'rowwise_sum', 'rowwise_sum': {'operation': 'mean', 'attributes': {'dims': [-1], 'keepdim': True}},
                'specs': [s]}
        eps = {'kind': 'pointwise', 'pointwise': {'operation': 'add', 'attributes': {'scalar': 1e-5}}, 'specs': [s]}
        other_axis = {'kind': 'softmax', 'softmax': {'dim': 0}, 'specs': [s]}
        self.assertEqual(_region_attrs(softmax), ('softmax', {}))
        self.assertEqual(_region_attrs(mean), ('row_mean', {}))
        self.assertEqual(_region_attrs(eps), ('add', {'scalar': 1e-5}))
        self.assertTrue(all(eligible_group(g) for g in (softmax, mean, eps)))
        self.assertFalse(eligible_group(other_axis))
        self.assertFalse(eligible_group(softmax, extended=False))  # the default 'whole' policy is unchanged
        plain_sum = {'kind': 'reduction', 'reduction': {'operation': 'sum', 'attributes': {'dims': [1], 'keepdim': True}},
                     'specs': [s]}
        cast = {'kind': 'pointwise', 'pointwise': {'operation': 'cast', 'attributes': {'dtype': 'float32'}}, 'specs': [s]}
        self.assertEqual(_region_attrs(plain_sum), ('row_sum', {}))
        self.assertEqual(_region_attrs(cast), ('cast', {'dtype': 'float32'}))
