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


if __name__ == '__main__':
    unittest.main()
