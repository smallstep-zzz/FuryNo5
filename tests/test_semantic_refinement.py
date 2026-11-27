import copy
from types import SimpleNamespace
import unittest

from tplmachine.semantic_refinement import refine_module_regions


def graph(*rows):
    return SimpleNamespace(graph=SimpleNamespace(nodes=[
        SimpleNamespace(name=f'n{i}', op='call_function', meta={
            'nn_module_stack': {str(j): (p, object) for j, p in enumerate(paths)}})
        for i, paths in enumerate(rows)]))


def region(name, nodes, **extra):
    return dict(name=name, node_ids=[f'n{i}' for i in nodes], **extra)


class SemanticRefinementTests(unittest.TestCase):
    def setUp(self):
        self.exported = graph([], ['layer.norm'], [], ['layer.norm'],
                              ['layer'], ['layer.attn.q'], ['layer.attn'], [])
        self.regions = [region('accepted', [0], blocks=[], evidence={'ok': [1]}),
                        region('failed', range(1, 7), blocks=['layer']),
                        region('tail', [7], blocks=[])]

    def test_scopes_gaps_preservation_and_no_mutation(self):
        before = copy.deepcopy(self.regions)
        metadata = copy.deepcopy([n.meta for n in self.exported.graph.nodes])
        rows = refine_module_regions(self.exported, self.regions, ['failed'])
        self.assertEqual(rows[0], before[0])
        self.assertEqual(rows[-1], before[-1])
        self.assertEqual([r['node_ids'] for r in rows[1:-1]],
                         [['n1', 'n2', 'n3'], ['n4'], ['n5', 'n6']])
        self.assertEqual(rows[1]['scopes'], ['layer.norm'])
        self.assertEqual(rows[2]['scopes'], [])
        self.assertEqual(rows[3]['scopes'], ['layer.attn'])
        self.assertTrue(all(r['parent_name'] == 'failed' for r in rows[1:-1]))
        self.assertEqual(rows, refine_module_regions(self.exported, self.regions, ['failed']))
        rows[0]['evidence']['ok'].append(2)
        self.assertEqual(self.regions, before)
        self.assertEqual([n.meta for n in self.exported.graph.nodes], metadata)

    def test_refine_scopes_one_level(self):
        exported = graph(['p.a.x'], ['p.a.y'], ['p.b'])
        rows = refine_module_regions(exported, [region('p', range(3), blocks=['p'])], ['p'])
        refined = refine_module_regions(exported, rows, [rows[0]['name']])
        self.assertEqual([r['scopes'] for r in refined], [['p.a.x'], ['p.a.y'], ['p.b']])
        self.assertEqual(refined[-1], rows[-1])

    def test_invalid_coverage(self):
        for ids in ([0, 1, 1, 3, 4, 5, 6, 7], [0, 1], list(reversed(range(8)))):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                refine_module_regions(self.exported, [region('bad', ids)], [])

    def test_ambiguous_missing_reentered_or_unsplittable(self):
        cases = [([['p.a'], ['p.b'], ['p.a']], ['p']),
                 ([['p.a'], ['p'], ['p.a']], ['p']),
                 ([['p.a', 'p.b'], ['p.b']], ['p']),
                 ([[], []], ['p']),
                 ([['p'], ['p']], ['p']),
                 ([['p.a'], ['p.a']], ['p']),
                 ([['p.a.x'], ['p.b']], ['p', 'p.a'])]
        for paths, parents in cases:
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                refine_module_regions(graph(*paths),
                                      [region('failed', range(len(paths)), blocks=parents)], ['failed'])

    def test_scope_crosses_region_boundary(self):
        with self.assertRaises(ValueError):
            refine_module_regions(graph(['p.a'], ['p.b'], ['p.c']),
                                  [region('a', [0, 1], blocks=['p']), region('b', [2])], ['a'])

    def test_unknown_failure_and_bad_metadata(self):
        with self.assertRaises(ValueError):
            refine_module_regions(self.exported, self.regions, ['unknown'])
        self.exported.graph.nodes[1].meta['nn_module_stack'] = {'bad': 1}
        with self.assertRaises(ValueError):
            refine_module_regions(self.exported, self.regions, ['failed'])

    def test_actual_exported_module(self):
        import torch
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.seq = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU())
            def forward(self, x):
                return self.seq(x)
        exported = torch.export.export(Model(), (torch.ones(1, 2),))
        ids = [n.name for n in exported.graph.nodes if n.op in ('call_function', 'call_method')]
        rows = refine_module_regions(exported, [dict(name='failed', node_ids=ids, blocks=['seq'])], ['failed'])
        self.assertEqual([r['scopes'] for r in rows], [['seq.0'], ['seq.1']])
        self.assertEqual([n for r in rows for n in r['node_ids']], ids)


if __name__ == '__main__':
    unittest.main()
