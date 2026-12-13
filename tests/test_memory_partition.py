"""Run: python -m unittest tests/test_memory_partition.py  (stdlib only)"""
import unittest

from furyno5.coarse_adaptive import cut_cost, inside_split_layer, never_cut, one_breath, semantic_bisection
from furyno5.memory_partition import boundary_bytes, cut_points, describe, plan_units, risky

GIB = 2**30


def blocks(count, ops):
    return [dict(name=f'{b}_{i}', op=op, out_bytes=1 << 20, modules=[f'blocks.{b}']) for b in range(count)
            for i, op in enumerate(ops)]


class MemoryPartitionTest(unittest.TestCase):
    def test_measured_cases(self):
        linears, norm = blocks(1, ['linear'] * 6), blocks(1, ['pow', 'mean', 'rsqrt', 'mul'])
        self.assertIsNone(risky(linears, 40 * GIB))
        self.assertIsNone(risky(norm, 40 * GIB))
        self.assertIsNotNone(risky(linears + norm, 40 * GIB))
        ffn = [dict(op='linear', out_bytes=192 << 20), dict(op='linear', out_bytes=48 << 20)]
        self.assertIsNotNone(risky(ffn, 40 * GIB))
        self.assertIsNone(risky(ffn, 100 * GIB))

    def test_cut_keeps_activation_with_its_contraction_and_crosses_few_bytes(self):
        def node(name, op, module, size, *inputs):
            return dict(name=name, op=op, modules=[module], out_bytes=size, inputs=list(inputs))

        rows = [node('a', 'linear', 'm0', 100), node('b', 'mean', 'm1', 1, 'a'),
                node('c', 'linear', 'm2', 100, 'b'), node('d', 'gelu', 'm3', 100, 'c'),
                node('e', 'sum', 'm4', 100, 'd'), node('f', 'linear', 'm5', 100, 'e')]
        halves, reason = semantic_bisection(rows, [r['name'] for r in rows])
        self.assertEqual((halves[0], reason['boundary_bytes']), (['a', 'b'], 1))   # not the middle: 1 byte crosses
        self.assertTrue(cut_cost(rows, 3)[0])   # between linear c and its gelu
        self.assertEqual(boundary_bytes(rows, halves), 1)

    def test_chunks_of_one_call_count_once_and_a_residual_is_not_an_activation(self):
        chunks = [dict(name=f'c{i}', op='linear', modules=[f'a.split_call_1.split_chunk_{i}'], out_bytes=1, inputs=[]) for i in range(32)]
        self.assertIsNone(risky(chunks, 40 * GIB))
        rows = [dict(name=n, op=op, modules=[n], out_bytes=8, inputs=i) for n, op, i in
                (('x', 'linear', []), ('r', 'add', ['x']), ('n', 'layer_norm', ['r']), ('s', 'add', ['n', 'r']))]
        self.assertFalse(cut_cost(rows, 3)[0])   # r is read by the norm first; the later add is a residual

    def test_pieces_of_a_split_layer_never_part(self):
        pieces = [dict(name=f'c{b}_{i}', op='linear', modules=[f'm{b}', f'm{b}.split_call_1.split_chunk_{i}'], out_bytes=8, inputs=[])
                  for b in range(2) for i in range(4)]
        rows = []
        for b in range(2):
            rows += pieces[4*b:4*b+4] + [dict(name=f'cat{b}', op='cat', modules=[f'm{b}'], out_bytes=8, inputs=[f'c{b}_{i}' for i in range(4)])]
        self.assertEqual(inside_split_layer(rows), {1, 2, 3, 4, 6, 7, 8, 9})
        halves, _ = semantic_bisection(rows, [r['name'] for r in rows])
        self.assertEqual([len(h) for h in halves], [5, 5])
        self.assertEqual(cut_points(rows), [5])


    def test_plan_stays_under_the_limit_and_cuts_between_blocks(self):
        def rows(blocks, size):
            return [dict(name=f'n{b}_{i}', op='linear' if i < 2 else 'layer_norm', modules=[f'm{b}', f'm{b}.{i}'],
                         out_bytes=8, inputs=[f'n{b}_{i-1}'] if i else [], weight_bytes=size if i < 2 else 0)
                    for b in range(blocks) for i in range(3)]

        nodes = rows(60, 320 * 2**20)
        regions = plan_units(nodes, 15)
        self.assertEqual([len(r) for r in regions], [12] * 15)   # four whole blocks each
        self.assertEqual(sum(regions, []), [n['name'] for n in nodes])
        self.assertEqual(len(describe(nodes, regions, 40 * GIB)['units']), 15)
        self.assertEqual(len(plan_units(rows(60, 2**20), 15)), 1)   # 120 MiB in all: not worth a boundary

    def test_one_breath_chains_and_attention_stay_together(self):
        def row(name, op, *inputs):
            return dict(name=name, op=op, inputs=list(inputs), modules=[name])

        ffn = [row('a', 'linear'), row('g', 'gelu', 'a'), row('b', 'linear', 'g'), row('n', 'layer_norm', 'b')]
        self.assertEqual((one_breath(ffn), never_cut(ffn)), ({1, 2}, set()))
        attention = [row('q', 'linear'), row('k', 'linear'), row('v', 'linear'), row('kn', 'layer_norm', 'k'),
                     row('s', 'scaled_dot_product_attention', 'q', 'kn', 'v'), row('r', 'view', 's'), row('o', 'linear', 'r'),
                     row('x', 'layer_norm', 'o')]
        self.assertEqual(never_cut(attention), {1, 2, 3, 4, 5, 6})
        shared = [row('t', 'linear'), row('s', 'silu', 't'), row('m', 'linear', 's'), row('u', 'linear', 's')]
        self.assertEqual(one_breath(shared), set())   # one value feeding two layers is not one chain


if __name__ == '__main__':
    unittest.main()
