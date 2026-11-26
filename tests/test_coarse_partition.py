import importlib
import os
import sys
import unittest
from unittest.mock import patch

import tplmachine.coarse_partition as coarse_partition


class CoarsePartitionImportTests(unittest.TestCase):
    def test_lazy_torch_dependency_and_bounded_part_count(self):
        with patch.dict(sys.modules, {'torch': None}):
            importlib.reload(coarse_partition)
            for parts in (1, 5, True, 2.0):
                with self.subTest(parts=parts), self.assertRaisesRegex(ValueError, '2..4') as caught:
                    coarse_partition.partition_exported(None, (), parts)
                self.assertEqual(caught.exception.partition_metadata['phase'], 'validation')


@unittest.skipUnless(os.environ.get('FURY_TEST_TORCH') == '1', 'explicit Torch oracle opt-in')
class CoarsePartitionTorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        torch.set_num_threads(2)

    def fixture(self):
        torch = self.torch

        class Branch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('scale', torch.tensor(.25))

            def forward(self, x):
                first = (x*self.scale).relu()
                value = first+1
                value = value.sigmoid()
                value = value*2
                value = value-1
                value = value.abs()
                return value+first, first

        model = Branch().eval().requires_grad_(False)
        x = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)-12
        return torch.export.export(model, (x,), strict=False), (x,)

    def test_balanced_macro_exports_preserve_source_state_and_root_values(self):
        torch = self.torch
        for count in (2, 3, 4):
            with self.subTest(parts=count):
                exported, inputs = self.fixture()
                code = exported.graph_module.code
                nodes = list(exported.graph.nodes)
                meta = [node.meta.copy() for node in nodes]
                state = {name: value.data_ptr() for name, value in exported.state_dict.items()}
                expected = exported.module()(*inputs)
                root, parts, captured = coarse_partition.partition_exported(exported, inputs, count)
                self.assertEqual(len(parts), count)
                self.assertEqual(list(parts), list(captured))
                self.assertEqual(root.meta['coarse_partition']['call_order'], list(parts))
                counts = root.meta['coarse_partition']['operation_counts']
                self.assertLessEqual(max(counts)-min(counts), 1)
                torch.testing.assert_close(root(*inputs), expected, atol=0, rtol=0)
                self.assertEqual(exported.graph_module.code, code)
                self.assertEqual(list(exported.graph.nodes), nodes)
                for node, original_meta in zip(nodes, meta, strict=True):
                    self.assertFalse(hasattr(node, '_fx_partition'))
                    self.assertEqual(node.meta.keys(), original_meta.keys())
                    for key in original_meta:
                        self.assertIs(node.meta[key], original_meta[key])
                self.assertEqual({name: value.data_ptr() for name, value in exported.state_dict.items()}, state)
                self.assertTrue(any(value.data_ptr() in state.values() for args in captured.values() for value in args))
                for name, arguments in captured.items():
                    torch.testing.assert_close(parts[name].module()(*arguments),
                                               root.get_submodule(name)(*arguments), atol=0, rtol=0)

    def test_tensor_output_wrapper_is_preserved(self):
        torch = self.torch

        class Simple(torch.nn.Module):
            def forward(self, x):
                return (x+1).relu()*2

        inputs = (torch.tensor([-0., -2., 1., 3.]),)
        exported = torch.export.export(Simple(), inputs, strict=False)
        root, _, _ = coarse_partition.partition_exported(exported, inputs)
        self.assertIsInstance(root(*inputs), torch.Tensor)
        torch.testing.assert_close(root(*inputs), exported.module()(*inputs), atol=0, rtol=0)

    def test_explicit_semantic_cuts_preserve_branches_and_reject_invalid_boundaries(self):
        exported,inputs=self.fixture()
        operations=[n.name for n in exported.graph.nodes if n.op=='call_function']
        root,parts,_=coarse_partition.partition_exported(exported,inputs,2,cut_after=[operations[1]])
        self.assertEqual(len(parts),2)
        self.assertEqual(root.meta['coarse_partition']['operation_counts'],[2,len(operations)-2])
        self.assertEqual(root.meta['coarse_partition']['cut_after'],[operations[1]])
        self.torch.testing.assert_close(root(*inputs),exported.module()(*inputs),atol=0,rtol=0)
        for cuts in ([],['missing'],[operations[-1]],[operations[1],operations[1]]):
            with self.subTest(cuts=cuts),self.assertRaises(ValueError):
                coarse_partition.partition_exported(exported,inputs,2,cut_after=cuts)
        with self.assertRaises(ValueError):
            coarse_partition.partition_exported(exported,inputs,3,cut_after=[operations[2],operations[1]])

    def test_noncontiguous_independent_branch_regions_preserve_dependencies(self):
        torch=self.torch
        class Fork(torch.nn.Module):
            def forward(self,x):
                first=x*2
                second=x+1
                return first.relu(),second
        inputs=(torch.tensor([-1.,0.,2.]),)
        original=torch.export.export(Fork(),inputs,strict=False)
        names=[n.name for n in original.graph.nodes if n.op=='call_function']
        groups=[[names[0],names[2]],[names[1]]]
        root,_,_=coarse_partition.partition_exported(original,inputs,2,regions=groups)
        torch.testing.assert_close(root(*inputs),original.module()(*inputs),atol=0,rtol=0)
        self.assertEqual(root.meta['coarse_partition']['operation_counts'],[2,1])
        for bad in ([[names[0]],names[1:2]],[[names[0],names[0]],names[1:]],
                    [names,[]],[names,['missing']],names):
            with self.subTest(regions=bad),self.assertRaises(ValueError):
                coarse_partition.partition_exported(original,inputs,2,regions=bad)
        with self.assertRaises(ValueError):
            coarse_partition.partition_exported(original,inputs,2,cut_after=[names[0]],regions=groups)

    def test_rejects_mutation_grad_and_nested_inputs_before_capture(self):
        torch = self.torch

        class Mutate(torch.nn.Module):
            def forward(self, x):
                x.add_(1)
                return x*2

        x = torch.ones(4)
        mutation = torch.export.export(Mutate(), (x.clone(),), strict=False)
        with self.assertRaisesRegex(ValueError, '[Mm]ut'):
            coarse_partition.partition_exported(mutation, (x,))
        exported, inputs = self.fixture()
        with self.assertRaisesRegex(ValueError, 'flat frozen'):
            coarse_partition.partition_exported(exported, ((inputs[0],),))
        with self.assertRaisesRegex(ValueError, 'flat frozen'):
            coarse_partition.partition_exported(exported, (inputs[0].requires_grad_(),))

        class Trainable(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4))

            def forward(self, x):
                return (x*self.weight).relu()

        trainable = torch.export.export(Trainable(), (x,), strict=False)
        with self.assertRaisesRegex(ValueError, 'state.*frozen'):
            coarse_partition.partition_exported(trainable, (x,))

    def test_tensor_indexing_in_root_is_rejected_with_partial_metadata(self):
        import operator
        torch = self.torch
        exported, inputs = self.fixture()
        graph = torch.fx.Graph()
        x = graph.placeholder('x')
        value = graph.call_module('first', (x,))
        value = graph.call_function(operator.getitem, (value, 0))
        value = graph.call_module('second', (value,))
        graph.output((value, value))
        parent = torch.nn.Module()
        parent.add_module('first', torch.nn.Identity())
        parent.add_module('second', torch.nn.Identity())
        invalid_root = torch.fx.GraphModule(parent, graph)
        with patch('torch.fx.passes.split_module.split_module', return_value=invalid_root):
            with self.assertRaisesRegex(ValueError, 'never Tensor indexing') as caught:
                coarse_partition.partition_exported(exported, inputs)
        self.assertEqual(caught.exception.partition_metadata['call_order'], ['first'])


if __name__ == '__main__':
    unittest.main()
