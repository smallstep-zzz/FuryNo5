import copy
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from tplmachine.bounded_trig import build_bounded_trig, collect_bounded_trig, compile_bounded_trig
from tplmachine.static_values import collect_static_values, static_tensor_sha256
from tplmachine.tcl_layout import _strides


def capture(model, args):
    from tplmachine.edf_export import bind_exported
    ep = torch.export.export(model, args, strict=False)
    return ep, bind_exported(ep, args)


@unittest.skipIf(torch is None, 'optional PyTorch')
class BoundedTrigTests(unittest.TestCase):
    def fixture(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('frequencies', torch.tensor([1., .125, .03125, .00390625], dtype=torch.bfloat16))
            def forward(self, runtime):
                positions = torch.arange(16, dtype=torch.float32).unsqueeze(1)
                frequencies = self.frequencies.float().unsqueeze(0)
                phase = positions * frequencies
                phase = torch.cat((phase, phase), -1)
                return phase.sin(), phase.cos(), runtime
        model = Model().eval()
        ep, binding = capture(model, (torch.ones(1),))
        return model, ep, binding

    def test_static_iota_frozen_buffer_mul_cat_produces_guarded_generic_requests(self):
        model, ep, binding = self.fixture()
        values, provenance = collect_static_values(ep, binding, with_provenance=True)
        records = collect_bounded_trig(ep, binding, static_values=values, static_provenance=provenance)
        self.assertEqual(len(records), 2)
        for node, request in records.items():
            self.assertEqual(request['attributes']['operation'], str(node.target).split('.')[1])
            self.assertEqual(request['operands'], [node.args[0]])
            proof = request['attributes']['proof']
            self.assertGreaterEqual(proof['max_abs_bound'], 15.)
            self.assertLess(proof['max_abs_bound'], 16.)
            self.assertEqual(proof['shape'], [16, 8])
            self.assertIn(node.args[0].name, proof['expression_nodes'])
            self.assertTrue(proof['seed_nodes'])
            guard, = request['frozen_buffer_guards']
            self.assertEqual(guard, {'target': 'frequencies', 'shape': [4], 'dtype': 'bfloat16',
                                     'sha256': static_tensor_sha256(model.frequencies)})
            spec = {'shape': [16, 8], 'stride': [8, 1], 'dtype': 'float32'}
            program = build_bounded_trig([spec], request['attributes'])
            self.assertEqual(program.shape, (16, 8))
            self.assertIn('to_i31', program.dsl); self.assertIn('to_f31', program.dsl)
            self.assertIn('f0.0019353071795864768', program.dsl)
            self.assertEqual(program.dsl.count('tk.Interleaving('), 2)
        self.assertEqual(records, collect_bounded_trig(ep, binding))
        # Proof collection does not consume or rewrite the original phase graph.
        self.assertTrue(any(str(n.target) == 'aten.mul.Tensor' for n in ep.graph.nodes))
        self.assertTrue(any(str(n.target) == 'aten.cat.default' for n in ep.graph.nodes))

    def test_runtime_inputs_and_parameter_values_cannot_become_range_proof(self):
        class Dynamic(torch.nn.Module):
            def forward(self, x):return x.sin(), (x * .01).cos()
        ep, binding = capture(Dynamic(), (torch.zeros(16),))
        self.assertEqual(collect_bounded_trig(ep, binding), {})
        # Even an explicitly supplied runtime-placeholder value is not a seed.
        placeholder = next(n for n in ep.graph.nodes if n.op == 'placeholder')
        self.assertEqual(collect_bounded_trig(ep, binding, static_values={placeholder.name: torch.zeros(16)},
                                            static_provenance={placeholder.name: {'operator': str(placeholder.target), 'buffer_dependencies': []}}), {})
        class Parameter(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.frequency = torch.nn.Parameter(torch.ones(16), requires_grad=False)
            def forward(self, x):return self.frequency.float().sin(), x
        ep, binding = capture(Parameter(), (torch.ones(1),))
        self.assertEqual(collect_bounded_trig(ep, binding), {})

    def test_direct_fp32_frequency_buffer_is_guarded_without_a_copy_node(self):
        class Rotary(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('frequency', torch.linspace(.01, 1, 32), persistent=False)

            def forward(self, x):
                positions = torch.arange(40).reshape(1, 40, 1).float()
                half = positions * self.frequency
                phase = torch.cat((half, half), dim=-1)
                return x + phase.cos(), x + phase.sin()

        model = Rotary()
        ep, binding = capture(model, (torch.zeros(1, 40, 64),))
        self.assertEqual(len(collect_bounded_trig(ep, binding)), 2)
        for record in collect_bounded_trig(ep, binding).values():
            guard, = record['frozen_buffer_guards']
            self.assertEqual(guard['target'], 'frequency')
            self.assertEqual(guard['sha256'], static_tensor_sha256(model.frequency))

    def test_dynamic_sigmoid_phase_keeps_finite_bound_and_rejects_unsafe_divisor(self):
        class Bounded(torch.nn.Module):
            def forward(self, x):
                phase = x.sigmoid() * (2 * math.pi)
                return (phase / 0.5).sin(), (phase / 0.).cos()
        ep, binding = capture(Bounded(), (torch.zeros(1, 300, 64),))
        record, = collect_bounded_trig(ep, binding).values()
        proof = record['attributes']['proof']
        self.assertGreaterEqual(proof['max_abs_bound'], 4 * math.pi)
        self.assertLess(proof['max_abs_bound'], 12.567)
        spec = {'shape': [1, 300, 64], 'stride': [19200, 64, 1], 'dtype': 'float32'}
        source = build_bounded_trig([spec], record['attributes']).dsl
        self.assertLess(source.index('read(original)'), source.index('to_i31'))
    def test_static_only_values_need_no_buffer_guard_but_keep_proof(self):
        class Model(torch.nn.Module):
            def forward(self, x):
                phase = torch.arange(16, dtype=torch.float32) * .125
                return phase.sin(), x
        ep, binding = capture(Model(), (torch.ones(1),))
        records = collect_bounded_trig(ep, binding)
        self.assertEqual(len(records), 1)
        request = next(iter(records.values()))
        self.assertEqual(request['frozen_buffer_guards'], [])
        self.assertLess(request['attributes']['proof']['max_abs_bound'], 2.)

    def test_static_matmul_and_layouts_extend_proof_without_evaluating_runtime_math(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.register_buffer('frequency', torch.tensor([1., .125], dtype=torch.bfloat16))
            def forward(self, x):
                left = self.frequency.float().reshape(1, 2, 1)
                right = torch.arange(16, dtype=torch.float32).reshape(1, 1, 16)
                phase = (left @ right).transpose(1, 2)
                return phase.cos().contiguous(), x
        ep, binding = capture(Model(), (torch.ones(1),))
        records = collect_bounded_trig(ep, binding)
        self.assertEqual(len(records), 1)
        request = next(iter(records.values()))
        self.assertEqual(request['attributes']['proof']['shape'], [1, 16, 2])
        self.assertLess(request['attributes']['proof']['max_abs_bound'], 16.)
        self.assertEqual(request['frozen_buffer_guards'][0]['target'], 'frequency')

    def test_proof_matmul_is_equal_batch_fp32_only_with_conservative_gamma_bound(self):
        for dtype in (torch.bfloat16, torch.float32):
            class Model(torch.nn.Module):
                def forward(self, x):
                    left = torch.ones((1, 2, 4), dtype=dtype)
                    right = torch.ones((1, 4, 3), dtype=dtype)
                    return (left @ right).float().sin(), x
            ep, binding = capture(Model(), (torch.ones(1),))
            records = collect_bounded_trig(ep, binding)
            if dtype == torch.bfloat16:
                self.assertEqual(records, {})
            else:
                self.assertEqual(len(records), 1)
                bound = next(iter(records.values()))['attributes']['proof']['max_abs_bound']
                self.assertGreaterEqual(bound, 4/(1-8*2**-24))
                self.assertLess(bound, 4.001)

    def test_out_of_range_nonfinite_large_or_gradient_buffers_remain_boundaries(self):
        for value in (torch.tensor([10001.]), torch.tensor([float('nan')]),
                      torch.ones(16385), torch.ones(4, requires_grad=True)):
            class Model(torch.nn.Module):
                def __init__(self):
                    super().__init__(); self.register_buffer('phase', value)
                def forward(self, x):return self.phase.float().clone().sin(), x
            ep, binding = capture(Model(), (torch.ones(1),))
            self.assertEqual(collect_bounded_trig(ep, binding), {})
        class Overflow(torch.nn.Module):
            def forward(self, x):return (torch.arange(16, dtype=torch.float32) * 1000).sin(), x
        ep, binding = capture(Overflow(), (torch.ones(1),))
        self.assertEqual(collect_bounded_trig(ep, binding), {})

    def test_frozen_snapshot_proof_survives_mutation_and_requires_changed_runtime_guard(self):
        model, ep, binding = self.fixture()
        records = collect_bounded_trig(ep, binding)
        request = next(iter(records.values()))
        old = copy.deepcopy(request['attributes']['proof'])
        model.frequencies.add_(1)
        self.assertNotEqual(request['frozen_buffer_guards'][0]['sha256'], static_tensor_sha256(model.frequencies))
        self.assertEqual(request['attributes']['proof'], old)

    def test_build_rejects_unproved_dynamic_precision_shapes_and_bad_proof(self):
        _, ep, binding = self.fixture()
        attrs = next(iter(collect_bounded_trig(ep, binding).values()))['attributes']
        spec = {'shape': [16, 8], 'stride': [8, 1], 'dtype': 'float32'}
        invalid = [([spec], {'operation': 'sin'}), ([spec], attrs | {'dynamic_max': 1}),
                   ([spec | {'dtype': 'bfloat16'}], attrs), ([spec | {'stride': [1, 16]}], attrs),
                   ([spec | {'shape': [], 'stride': []}], attrs),
                   ([spec | {'shape': [True, 8]}], attrs),
                   ([spec | {'shape': [16385], 'stride': [1]}], attrs),
                   ([spec | {'stride': [8, True]}], attrs)]
        for proof_change in ({'method': 'sampled_runtime'}, {'max_abs_bound': 10001.},
                             {'max_abs_bound': float('nan')}, {'max_abs_bound': True},
                             {'shape': [8, 16]}, {'value_sha256': 'wrong'}, {'buffer_dependencies': None}):
            invalid.append(([spec], attrs | {'proof': attrs['proof'] | proof_change}))
        for specs, attributes in invalid:
            with self.subTest(attributes=attributes, specs=specs), self.assertRaises(ValueError):
                build_bounded_trig(specs, attributes)

    def test_compile_delegates_and_retains_required_guard_protocol_and_source_identity(self):
        _, ep, binding = self.fixture()
        request = next(iter(collect_bounded_trig(ep, binding).values()))
        spec = {'shape': [16, 8], 'stride': [8, 1], 'dtype': 'float32'}
        token = object()
        with patch('tplmachine.tcl_compiler.compile_source', return_value=SimpleNamespace(contract=token)) as compile:
            self.assertIs(compile_bounded_trig([spec], request['attributes'], artifact_root='private'), token)
        source, contract = compile.call_args.args
        self.assertEqual(contract['required_frozen_buffer_guards'], request['frozen_buffer_guards'])
        self.assertEqual(contract['source_identity']['proof'], request['attributes']['proof'])
        self.assertEqual(contract['source_identity']['input_domain'], {'finite': True, 'max_abs': 10000.})
        self.assertEqual(contract['tcl_rule'], 'proved_fp32_cody_waite_trig_v1')
        self.assertTrue(contract['numerical_contract']['inference_only'])
        self.assertIn('reshape(p0)', source)
        self.assertEqual(compile.call_args.kwargs, {'artifact_root': 'private'})


if __name__ == '__main__':
    unittest.main()
