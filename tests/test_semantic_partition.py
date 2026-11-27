import unittest
from types import SimpleNamespace
from tplmachine.coarse_partition import semantic_block_regions, partition_exported


def node(name, scope):
    return SimpleNamespace(name=name, op='call_function', meta={'nn_module_stack': {'scope': (scope, 'Block')}})


class SemanticRegionTests(unittest.TestCase):
    def test_complete_blocks_and_unscoped_interior_are_preserved(self):
        nodes = [node('prepare', '')]
        for index in range(6):
            nodes += [node(f'a{index}', f'encoder.blocks.{index}.attention'),
                      node(f'gap{index}', ''), node(f'b{index}', f'encoder.blocks.{index}.mlp')]
        nodes.append(node('head', 'head'))
        ep = SimpleNamespace(graph=SimpleNamespace(nodes=nodes))
        groups = semantic_block_regions(ep, 2)
        self.assertEqual([len(g['blocks']) for g in groups], [0, 2, 2, 2, 0])
        self.assertEqual([n for g in groups for n in g['node_ids']], [n.name for n in nodes])
        self.assertEqual(len(semantic_block_regions(ep, 1)), 8)

    def test_missing_or_interleaved_scopes_fail_closed(self):
        for nodes in ([node('x', '')], [node('a', 'layers.0'), node('b', 'layers.1'), node('c', 'layers.0')]):
            with self.assertRaises(ValueError):
                semantic_block_regions(SimpleNamespace(graph=SimpleNamespace(nodes=nodes)))
        for size in (0, True, 2.5):
            with self.assertRaises(ValueError):semantic_block_regions(None, size)

    def test_explicit_partition_bindings_reject_invalid_ids_without_sdk(self):
        for ids in ({'x': True}, {'x': 0, 'y': 2}, {'x': 0}):
            with self.assertRaises(ValueError):partition_exported(None, (), node_regions=ids)


class SemanticTorchTests(unittest.TestCase):
    def test_more_than_four_regions_keep_changed_inputs_and_parameter_roles(self):
        import torch
        from torch.export.graph_signature import InputKind
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(6)])
            def forward(self, x):
                skip = x
                for block in self.blocks:x = block(x).relu()
                return x + skip
        model = Model().eval().requires_grad_(False)
        x = torch.randn(2, 4)
        ep = torch.export.export(model, (x,), strict=False)
        regions = semantic_block_regions(ep, 1)
        bindings = {name: index for index, region in enumerate(regions) for name in region['node_ids']}
        root, exports, _ = partition_exported(ep, (x,), bind_static_state=True, node_regions=bindings)
        self.assertGreater(len(exports), 4)
        with torch.no_grad():
            for value in (x, x + 1):torch.testing.assert_close(root(value), model(value), atol=0, rtol=0)
        self.assertTrue(any(spec.kind == InputKind.PARAMETER for part in exports.values() for spec in part.graph_signature.input_specs))
        bad = dict(bindings)
        from collections import Counter
        counts = Counter(bindings.values())
        bad.pop(next(name for name, region in bindings.items() if counts[region] > 1))
        with self.assertRaisesRegex(ValueError, 'cover every operation'):
            partition_exported(ep, (x,), node_regions=bad)
        bad = dict(bindings);keys = list(bad);bad[keys[0]], bad[keys[-1]] = bad[keys[-1]], bad[keys[0]]
        with self.assertRaisesRegex(ValueError, 'topological'):
            partition_exported(ep, (x,), node_regions=bad)

if __name__ == '__main__':unittest.main()
