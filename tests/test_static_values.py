"""Compile-time constants stay bounded and independent from runtime model data."""
import unittest
try:
    import torch
except ImportError:
    torch = None

from tplmachine.static_values import collect_static_values, static_tensor_sha256


def capture(model, args):
    from tplmachine.edf_export import bind_exported
    ep = torch.export.export(model, args, strict=False)
    return ep, bind_exported(ep, args)


@unittest.skipIf(torch is None, 'optional PyTorch')
class StaticValues(unittest.TestCase):
    def test_large_literal_uniform_mask_reduces_without_reading_user_mask(self):
        class Model(torch.nn.Module):
            def forward(self, incoming):
                uniform = torch.ones((1, 1, 384, 384), dtype=torch.int64)

                def count(mask):
                    resized = torch.nn.functional.interpolate(mask.float(), (24, 24))
                    return (~resized.to(torch.bool)[:, 0]).sum((1, 2))

                return count(uniform), count(incoming)

        model = Model()
        args = (torch.zeros((1, 1, 384, 384), dtype=torch.int64),)
        ep, binding = capture(model, args)
        values, provenance = collect_static_values(ep, binding, with_provenance=True)
        static, dynamic = (spec.arg.name for spec in ep.graph_signature.output_specs)
        torch.testing.assert_close(values[static], model(*args)[0], rtol=0, atol=0)
        self.assertNotIn(dynamic, provenance)
        large = next(n for n in ep.graph.nodes if n.target is torch.ops.aten.ones.default)
        self.assertNotIn(large.name, values)
        self.assertEqual(provenance[large.name]['buffer_dependencies'], [])

    def test_coordinate_grid_and_frequency_table_do_not_read_runtime_values(self):
        class Model(torch.nn.Module):
            def forward(self, pixels, denominator):
                axis = torch.linspace(0, 5, 6, dtype=torch.float32)
                yy, xx = torch.meshgrid(axis, axis, indexing='ij')
                coordinates = torch.stack((xx, yy), dim=-1)
                ticks = torch.arange(8, dtype=torch.float32)
                phase = 10000.0 ** (2 * torch.floor(ticks / 2) / 8)
                return coordinates, phase, pixels / denominator

        model = Model()
        args = (torch.ones(2), torch.ones(2))
        ep, binding = capture(model, args)
        values, provenance = collect_static_values(ep, binding, with_provenance=True)
        coord, phase, dynamic = (spec.arg.name for spec in ep.graph_signature.output_specs)
        torch.testing.assert_close(values[coord], model(*args)[0], rtol=0, atol=0)
        torch.testing.assert_close(values[phase], model(*args)[1], rtol=0, atol=0)
        self.assertNotIn(dynamic, values)
        self.assertEqual(provenance[phase]['buffer_dependencies'], [])
        self.assertTrue(any(record['operator'] == 'aten.meshgrid.indexing' for record in provenance.values()))

    def test_literal_mask_counts_normalize_coordinate_grid_with_exact_fp32(self):
        class Model(torch.nn.Module):
            def forward(self, pixels):
                y, x = torch.meshgrid(torch.linspace(0, 23, 24), torch.linspace(0, 23, 24), indexing='ij')
                valid = torch.ones((1, 384, 384), dtype=torch.int64)
                valid = torch.nn.functional.interpolate(valid[:, None].float(), (24, 24)).to(torch.bool)
                sizes = torch.stack((valid[:, 0, 0].sum(1), valid[:, 0, :, 0].sum(1)), dim=-1)
                coords = torch.cat((x.unsqueeze(-1), y.unsqueeze(-1)), -1)
                return (coords[None] + 0.5) / sizes.reshape(1, 1, 1, 2), pixels

        model = Model()
        args = (torch.ones(1),)
        ep, binding = capture(model, args)
        values, provenance = collect_static_values(ep, binding, with_provenance=True)
        grid = ep.graph_signature.output_specs[0].arg.name
        self.assertFalse(provenance[grid]['buffer_dependencies'])
        torch.testing.assert_close(values[grid], model(*args)[0], atol=0, rtol=0)

    def test_buffer_indices_generators_and_boolean_values_keep_exact_dtypes(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('positions', torch.arange(32).reshape(1, 32))
                self.register_buffer('types', torch.zeros(1, 32, dtype=torch.int64))

            def forward(self, ids, mask):
                positions = self.positions[:, :ids.shape[1]]
                token_types = self.types.expand(ids.shape[0], -1).gather(1, positions)
                indexes = torch.arange(ids.shape[1])
                scalar = ids.new_ones([], dtype=torch.bool)
                predicate = (indexes.unsqueeze(0) >= 0) & scalar
                zero = torch.zeros([], dtype=torch.bfloat16)
                return ids + token_types, positions, predicate, zero, mask[:, indexes]

        model = Model()
        ep, binding = capture(model, (torch.ones(1, 4, dtype=torch.int32), torch.ones(1, 4)))
        values, records = collect_static_values(ep, binding, with_provenance=True)
        nodes = {n.name: n for n in ep.graph.nodes}
        gathered = next(name for name in values if str(nodes[name].target) == 'aten.gather.default')
        torch.testing.assert_close(values[gathered], torch.zeros(1, 4, dtype=torch.int64))
        roots = records[gathered]['buffer_dependencies']
        self.assertEqual({r['target'] for r in roots}, {'positions', 'types'})
        for root in roots:
            self.assertEqual(root['sha256'], static_tensor_sha256(getattr(model, root['target'])))
        for name, value in values.items():
            self.assertEqual(value.device.type, 'cpu')
            self.assertFalse(value.requires_grad)
            self.assertTrue(value.is_contiguous())
            self.assertEqual(value.dtype, nodes[name].meta['val'].dtype)
        scalar = next(n for n in nodes.values() if str(n.target) == 'aten.new_ones.default')
        self.assertEqual(values[scalar.name].shape, torch.Size([]))
        self.assertIs(values[scalar.name].item(), True)
        self.assertEqual(records[scalar.name]['buffer_dependencies'], [])
        zero = next(n for n in nodes.values() if str(n.target) == 'aten.zeros.default')
        self.assertEqual(values[zero.name].dtype, torch.bfloat16)
        self.assertEqual(values[zero.name].ndim, 0)
        self.assertNotIn('add', values)
        for node in nodes.values():
            if str(node.target) == 'aten.index.Tensor':
                self.assertNotIn(node.name, values)

    def test_parameters_user_inputs_and_model_math_are_boundaries(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4), requires_grad=False)
                self.register_buffer('buffer', torch.arange(4, dtype=torch.float32))

            def forward(self, x):
                return x.view(2, 2), self.weight.view(2, 2), self.buffer.sum(), self.buffer * 2

        ep, binding = capture(Model(), (torch.ones(4),))
        self.assertEqual(collect_static_values(ep, binding), {})

    def test_new_constructors_use_only_reference_metadata(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return x.new_zeros([2]), x.new_full([], 7), x.new_ones([], dtype=torch.bool), x >= 0

        ep, binding = capture(Model(), (torch.tensor([-100, 12], dtype=torch.int64),))
        values, records = collect_static_values(ep, binding, with_provenance=True)
        self.assertEqual(len(values), 3)
        self.assertEqual(sorted(v.dtype == torch.int64 for v in values.values()), [False, True, True])
        for record in records.values():
            self.assertEqual(record['source_nodes'], [])
            self.assertEqual(record['buffer_dependencies'], [])

    def test_buffer_aliases_of_parameters_are_not_read(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(4), requires_grad=False)
                self.register_buffer('alias', self.weight.detach())

            def forward(self, x):
                return self.alias.view(2, 2), self.weight.clone(), x

        ep, binding = capture(Model(), (torch.ones(1),))
        self.assertEqual(collect_static_values(ep, binding), {})

    def test_nonfinite_values_and_gradient_buffers_are_not_folded(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('bad', torch.tensor([float('nan')]))
                self.register_buffer('grad', torch.ones(1, requires_grad=True))
                self.register_buffer('large', torch.tensor([1e30]))

            def forward(self, x):
                return self.bad.clone(), self.grad.clone(), self.large.to(torch.float16), torch.full([], float('inf'))

        ep, binding = capture(Model(), (torch.ones(1),))
        self.assertEqual(collect_static_values(ep, binding), {})

    def test_mutating_graph_is_not_folded(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('counter', torch.zeros(1))

            def forward(self, x):
                self.counter.add_(1)
                return torch.ones(1), x

        ep = torch.export.export(Model(), (torch.ones(1),), strict=False)
        from types import SimpleNamespace
        self.assertEqual(collect_static_values(ep, SimpleNamespace()), {})

    def test_buffer_snapshot_has_no_alias_and_provenance_detects_change(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('positions', torch.arange(4))

            def forward(self, x):
                return self.positions.view(2, 2), x

        model = Model()
        ep, binding = capture(model, (torch.ones(1),))
        values, provenance = collect_static_values(ep, binding, with_provenance=True)
        name = next(iter(values))
        before = values[name].clone()
        digest = provenance[name]['buffer_dependencies'][0]['sha256']
        model.positions.add_(10)
        torch.testing.assert_close(values[name], before)
        self.assertNotEqual(digest, static_tensor_sha256(model.positions))

    def test_buffer_hash_includes_dtype_shape_and_signed_zero(self):
        value = torch.tensor([1, 2], dtype=torch.int32)
        self.assertNotEqual(static_tensor_sha256(value), static_tensor_sha256(value.reshape(1, 2)))
        self.assertNotEqual(static_tensor_sha256(value), static_tensor_sha256(value.view(torch.uint8)))
        self.assertNotEqual(static_tensor_sha256(torch.tensor(0.0)), static_tensor_sha256(torch.tensor(-0.0)))

    def test_tensor_and_total_budgets_block_large_allocations_and_buffers(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('big', torch.arange(8193))

            def forward(self, x):
                tiny_slice = self.big[:1]
                huge = torch.ones(100_000)
                constants = [torch.full([8192], i, dtype=torch.int64) for i in range(20)]
                return tiny_slice, huge, tuple(constants), x

        ep, binding = capture(Model(), (torch.ones(1),))
        values = collect_static_values(ep, binding)
        self.assertEqual(len(values), 16)
        self.assertEqual(sum(v.numel()*v.element_size() for v in values.values()), 1 << 20)
        self.assertTrue(all(v.numel()*v.element_size() <= 64 << 10 for v in values.values()))

    def test_mismatched_binding_names_fail_before_buffer_reads(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                return torch.zeros([]), x

        ep, binding = capture(Model(), (torch.ones(1),))
        binding.contract['inputs'][0]['name'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'names'):
            collect_static_values(ep, binding)


if __name__ == '__main__':
    unittest.main()
