import unittest
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional Torch')
class AliasBinding(unittest.TestCase):
    def fixture(self):
        graph = torch.fx.Graph()
        source = graph.placeholder('x')
        alias = graph.call_function(torch.ops.aten.alias.default, (source,))
        x = torch.empty(2, 8)
        source.meta['val'] = x
        alias.meta['val'] = torch.ops.aten.alias.default(x)
        return source, alias, {'x': 'bound_x'}, {
            'bound_x': {'shape': [2, 8], 'stride': [8, 1], 'dtype': 'float32', 'kind': 'user_input'}}

    def test_alias_reuses_existing_binding_without_an_execution_step(self):
        from tplmachine.execution_plan import _bind_value_alias
        source, alias, names, tensors = self.fixture()
        _bind_value_alias(alias, names, tensors)
        self.assertEqual(names[alias.name], names[source.name])
        self.assertEqual(list(tensors), ['bound_x'])

    def test_corrupt_stride_dtype_offset_and_kwargs_are_rejected(self):
        from tplmachine.execution_plan import _bind_value_alias
        for variant in ('dtype', 'stride', 'offset', 'kwargs', 'binding'):
            with self.subTest(variant=variant):
                source, alias, names, tensors = self.fixture()
                if variant == 'dtype':alias.meta['val'] = torch.empty(2, 8, dtype=torch.bfloat16)
                if variant == 'stride':alias.meta['val'] = torch.empty_strided((2, 8), (1, 2))
                if variant == 'offset':alias.meta['val'] = torch.empty(17)[1:].reshape(2, 8)
                if variant == 'kwargs':alias.kwargs = {'copy': True}
                if variant == 'binding':tensors['bound_x']['dtype'] = 'bfloat16'
                with self.assertRaises(ValueError):_bind_value_alias(alias, names, tensors)
                self.assertNotIn(alias.name, names)

    def prepared_clone(self, source_stride=(1, 128), spec_stride=(16, 1)):
        graph = torch.fx.Graph()
        source = graph.placeholder('x')
        clone = graph.call_function(torch.ops.aten.clone.default, (source,), {'memory_format': torch.contiguous_format})
        source.meta['val'] = torch.empty_strided((128, 16), source_stride)
        clone.meta['val'] = torch.ops.aten.clone.default(source.meta['val'], memory_format=torch.contiguous_format)
        return source, clone, {'x': 'bound_x'}, {
            'bound_x': {'shape': [128, 16], 'stride': list(spec_stride), 'dtype': 'float32', 'kind': 'intermediate'}}

    def test_contiguous_clone_of_a_prepared_constant_reuses_its_binding(self):
        from tplmachine.execution_plan import _bind_value_alias
        source, clone, names, tensors = self.prepared_clone()
        self.assertTrue(_bind_value_alias(clone, names, tensors, {source: {}}))
        self.assertEqual(names[clone.name], 'bound_x')

    def test_clone_is_not_aliased_unless_the_source_is_prepared_and_contiguous(self):
        from tplmachine.execution_plan import _bind_value_alias
        source, clone, names, tensors = self.prepared_clone()
        self.assertFalse(_bind_value_alias(clone, names, tensors))
        source, clone, names, tensors = self.prepared_clone(spec_stride=(1, 128))
        self.assertFalse(_bind_value_alias(clone, names, tensors, {source: {}}))
        self.assertNotIn(clone.name, names)


if __name__ == '__main__':
    unittest.main()
