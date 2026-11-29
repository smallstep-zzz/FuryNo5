import unittest

from tplmachine.aten_region_selection import select_regions


S = {'shape': [4, 8], 'dtype': 'bfloat16', 'stride': [8, 1]}


def group(name, kind, *args, **extra):
    return {'kind': kind, 'output': name, 'output_spec': S,
            'operands': list(args), 'specs': [S] * len(args), **extra}


def candidate(groups, outputs):
    """Stand-in for arithmetic admission, preserving topology for assertions."""
    ops = [g['kind'] for g in groups]
    produced = {g['output'] for g in groups}
    return {'key': '+'.join(ops), 'output': outputs[0],
            'operands': list(dict.fromkeys(x for g in groups for x in g['operands'] if x not in produced)),
            'region': {'nodes': [{'op': kind} for kind in ops]}}


class RegionSelection(unittest.TestCase):
    def test_sigmoid_gate_crosses_only_matching_sibling_wrappers(self):
        from tplmachine.execution_plan import _closed_region
        from tplmachine.tcl_region import eligible_group
        groups = [group('s', 'pointwise', 'x', pointwise={'operation': 'sigmoid', 'attributes': {}}),
                  group('y', 'pointwise', 'x', 's', pointwise={'operation': 'mul', 'attributes': {}})]
        for prefix, separator in [('block.act', '.'), ('upstream.model/0/act', '/')]:
            scopes = {'s': prefix + separator + 'sigmoid', 'y': prefix + separator + 'multiply'}
            def select(outputs, **options):
                return select_regions(groups, outputs, lambda x: x,
                    lambda gs, ys: _closed_region(gs, ys, extended=True),
                    allowed_kinds=eligible_group, scope_of=scopes, **options)[0]
            self.assertEqual([ids for ids, _ in select(['y'])], [(0, 1)])
            self.assertEqual(select(['s', 'y']), [])
            scopes['y'] = 'other' + separator + 'multiply'
            self.assertEqual(select(['y']), [])
        groups[1]['operands'] = ['z', 's']
        scopes = {'s': 'block.sigmoid', 'y': 'block.multiply'}
        selected, _ = select_regions(groups, ['y'], lambda x: x,
            lambda gs, ys: _closed_region(gs, ys, extended=True),
            allowed_kinds=eligible_group, scope_of=scopes)
        self.assertEqual(selected, [])

    def select(self, groups, outputs, aliases=None, **options):
        return select_regions(groups, outputs, lambda x: (aliases or {}).get(x, x), candidate,
                              allowed_kinds={'add', 'mul', 'relu'}, **options)

    def test_reconvergent_regions_can_skip_an_independent_step(self):
        groups = [group('a', 'add', 'x', 'y'), group('irrelevant', 'other', 'z'),
                  group('b', 'relu', 'a'), group('c', 'mul', 'a', 'b'),
                  group('d', 'other', 'c', 'irrelevant')]
        selected, report = self.select(groups, ['d'])
        self.assertEqual([idx for idx, _ in selected], [(0, 2, 3)])
        self.assertEqual(selected[0][1]['operands'], ['x', 'y'])
        self.assertEqual(selected[0][1]['output'], 'c')
        self.assertEqual(report['estimated_launches_removed'], 2)

    def test_alias_in_fragment_is_a_live_consumer_and_never_merged(self):
        groups = [group('a', 'add', 'x', 'y'), group('b', 'relu', 'a'),
                  group('pair0', 'relu', 'alias', outputs=['pair0', 'pair1']),
                  group('c', 'mul', 'b', 'pair1')]
        selected, _ = self.select(groups, ['c'], {'alias': 'a'})
        self.assertEqual([idx for idx, _ in selected], [(1, 3)])
        self.assertEqual(selected[0][1]['operands'], ['a', 'pair1'])

    def test_one_output_row_reduction_marked_swallowable_joins_a_region(self):
        row = {'shape': [4, 1], 'dtype': 'bfloat16', 'stride': [1, 1]}
        mean = group('m', 'rowwise_sum', 'x', outputs=['m'], scope='m', region_swallowable=True, output_spec=row)
        groups = [mean, group('c', 'sub', 'x', 'm', specs=[S, row])]
        selected, _ = select_regions(groups, ['c'], lambda x: x, candidate,
                                     allowed_kinds={'rowwise_sum', 'sub'})
        self.assertEqual([idx for idx, _ in selected], [(0, 1)])
        unmarked = dict(mean); unmarked.pop('region_swallowable')
        self.assertEqual(select_regions([unmarked, groups[1]], ['c'], lambda x: x, candidate,
                                        allowed_kinds={'rowwise_sum', 'sub'})[0], [])
        two = dict(mean, outputs=['m', 'm2'])  # a mark never opens a multi-output fragment
        self.assertEqual(select_regions([two, groups[1]], ['c'], lambda x: x, candidate,
                                        allowed_kinds={'rowwise_sum', 'sub'})[0], [])

    def test_returned_intermediate_and_edge_stride_are_protected(self):
        groups = [group('a', 'add', 'x', 'y'), group('b', 'relu', 'a')]
        self.assertEqual(self.select(groups, ['a', 'b'])[0], [])
        groups[1]['specs'] = [dict(S, stride=[1, 4])]
        self.assertEqual(self.select(groups, ['b'])[0], [])

    def test_repeated_templates_keep_all_nonoverlapping_occurrences(self):
        groups = [group('a', 'add', 'x', 'y'), group('b', 'relu', 'a'),
                  group('c', 'add', 'x', 'z'), group('d', 'relu', 'c')]
        selected, info = self.select(groups, ['b', 'd'])
        self.assertEqual([idx for idx, _ in selected], [(0, 1), (2, 3)])
        self.assertEqual(info['patterns'], [{'ops': ['add', 'relu'], 'occurrences': 2}])
        self.assertEqual(info['repeated_recipes'], [{'key': 'add+relu', 'occurrences': 2}])
        limited, info = self.select(groups, ['b', 'd'], max_candidates=1)
        self.assertEqual(len(limited), 1)
        self.assertTrue(info['truncated'])

    def test_explicit_scope_cut_is_respected(self):
        groups = [group('a', 'add', 'x', 'y'), group('b', 'relu', 'a')]
        self.assertEqual(self.select(groups, ['b'], scope_of={'a': 'one', 'b': 'two'})[0], [])

    def test_gate_joins_sibling_projections_owned_by_the_same_mlp(self):
        groups = [group('up', 'linear', 'x', 'w1'), group('gate', 'mul', 'up', 'activation'),
                  group('down', 'linear', 'gate', 'w2'), group('out', 'add', 'down', 'x')]
        scopes = {'up': 'layer.mlp.up', 'gate': 'layer.mlp', 'down': 'layer.mlp.down',
                  'out': 'layer'}
        candidates, _ = select_regions(groups, ['out'], lambda value: value, candidate,
                                       allowed_kinds={'linear', 'mul', 'add'}, scope_of=scopes,
                                       keep_alternatives=True)
        self.assertEqual(candidates[0][0], (0, 1, 2, 3))
        self.assertIn((0, 1, 2), [indices for indices, _ in candidates])
        scopes['up'] = 'other.mlp.up'
        candidates, _ = select_regions(groups, ['out'], lambda value: value, candidate,
                                       allowed_kinds={'linear', 'mul', 'add'}, scope_of=scopes,
                                       keep_alternatives=True)
        self.assertTrue(all(0 not in indices for indices, _ in candidates))


if __name__ == '__main__':
    unittest.main()
