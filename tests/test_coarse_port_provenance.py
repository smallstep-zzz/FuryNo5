import json
import operator
import unittest
from unittest.mock import patch

import torch
from tplmachine.coarse_partition import partition_exported


class PortProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_refinement_preserves_ordered_logical_ports_and_source(self):
        class Branch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([2., 3., 4.]), requires_grad=False)

            def forward(self, x, y):
                a = x*self.weight
                b = y+7
                c = (a-b).relu()
                return (c+1)+b, a, x

        inputs = (torch.tensor([1., 2., 3.]), torch.tensor([6., 7., 8.]))
        ep = torch.export.export(Branch(), inputs, strict=False)
        code = ep.graph_module.code
        nodes = list(ep.graph.nodes)
        original_meta = [n.meta.copy() for n in nodes]
        names = [n.name for n in ep.module().graph.nodes if n.op == 'call_function']
        for bound in (False, True):
            results = []
            for regions in ([0, 0, 1, 1, 2, 2], [0, 0, 1, 2, 3, 3]):
                root, exports, args = partition_exported(
                    ep, inputs, node_regions=dict(zip(names, regions)), bind_static_state=bound)
                metadata = root.meta['coarse_partition']['partitions']
                json.dumps(metadata)
                for name, row in metadata.items():
                    self.assertEqual(len(row['input_sources']), len(args[name]))
                    self.assertEqual(len(row['output_sources']), len(row['outputs']))
                    torch.testing.assert_close(exports[name].module()(*args[name]),
                                               root.get_submodule(name)(*args[name]), atol=0, rtol=0)
                torch.testing.assert_close(root(*inputs), ep.module()(*inputs), atol=0, rtol=0)
                results.append(metadata)
            coarse, refined = results
            self.assertEqual(coarse['submod_2']['input_sources'], ['relu', 'add'])
            self.assertEqual(coarse['submod_2']['output_sources'], ['add_2'])
            for field in ('input_sources', 'output_sources'):
                self.assertEqual(coarse['submod_2'][field], refined['submod_3'][field])
            first = coarse['submod_0']['input_sources']
            if bound:
                self.assertEqual(first, ['x', 'y'])
            else:
                self.assertEqual(first, ['x', {'get_attr': 'weight', 'node': 'weight'}, 'y'])
        self.assertEqual(ep.graph_module.code, code)
        self.assertEqual(list(ep.graph.nodes), nodes)
        for node, before in zip(nodes, original_meta):
            self.assertEqual(node.meta.keys(), before.keys())
            self.assertTrue(all(node.meta[key] is value for key, value in before.items()))
            self.assertFalse(hasattr(node, '_fx_partition'))

    def test_leaf_passthrough_and_root_container_extraction(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return (x+1)*2, x

        inputs = (torch.tensor([1., 4.]),)
        ep = torch.export.export(Model(), inputs, strict=False)
        parent = torch.nn.Module()
        leaf = torch.fx.Graph()
        x = leaf.placeholder('x')
        add = leaf.call_function(torch.ops.aten.add.Tensor, (x, 1))
        leaf.output((add, x))
        parent.first = torch.fx.GraphModule({}, leaf)
        leaf = torch.fx.Graph()
        add = leaf.placeholder('add')
        mul = leaf.call_function(torch.ops.aten.mul.Tensor, (add, 2))
        leaf.output(mul)
        parent.second = torch.fx.GraphModule({}, leaf)
        graph = torch.fx.Graph()
        x = graph.placeholder('x')
        pair = graph.call_module('first', (x,))
        add = graph.call_function(operator.getitem, (pair, 0))
        passthrough = graph.call_function(operator.getitem, (pair, 1))
        mul = graph.call_module('second', (add,))
        graph.output((mul, passthrough))
        root = torch.fx.GraphModule(parent, graph)
        with patch('torch.fx.passes.split_module.split_module', return_value=root):
            result, _, _ = partition_exported(ep, inputs)
        rows = result.meta['coarse_partition']['partitions']
        self.assertEqual(rows['first']['output_sources'], ['add_tensor', 'x'])
        self.assertEqual(rows['second']['input_sources'], ['add_tensor'])
        self.assertEqual(rows['second']['output_sources'], ['mul_tensor'])
        torch.testing.assert_close(result(*inputs), ep.module()(*inputs), atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
