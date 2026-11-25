import struct
import unittest

import torch

from tplmachine.research.ordered_layer_norm_plan import build_ordered_layer_norm_plan, ordered_layer_norm_request


class OrderedLayerNormPlanTest(unittest.TestCase):
    def test_static_plan_preserves_native_shapes_and_reuses_kernels(self):
        for shape in ((32, 1024), (1, 72, 72, 1024)):
            program = build_ordered_layer_norm_plan(shape)
            self.assertEqual(program.inputs, ('x', 'weight', 'bias'))
            self.assertEqual([program.tensors[x]['shape'] for x in program.outputs],
                             [list(shape), [*shape[:-1], 1], [*shape[:-1], 1]])
            self.assertLess(len(program.kernels), len(program.steps))
            self.assertEqual(set(program.kernels), {step['kernel'] for step in program.steps})
        with self.assertRaises(ValueError):
            build_ordered_layer_norm_plan((32, 1024), eps=1e-4)

    def test_epsilon_is_retained_and_changes_arithmetic_identity(self):
        a = build_ordered_layer_norm_plan((32, 128), eps=1e-5)
        b = build_ordered_layer_norm_plan((32, 128), eps=1e-6)
        self.assertEqual((a.epsilon, b.epsilon), (1e-5, 1e-6))
        self.assertNotEqual(set(a.kernels), set(b.kernels))
        for epsilon in (True, 0, -1e-6, 1e-4, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                build_ordered_layer_norm_plan((32, 128), eps=epsilon)

    def test_request_binds_native_tuple_outputs_individually(self):
        class Norm(torch.nn.Module):
            def forward(self, x, w, b):
                y, mean, rstd = torch.native_layer_norm(x, (x.shape[-1],), w, b, 1e-5)
                return rstd, y, mean

        args = torch.ones(32, 1024), torch.ones(1024), torch.zeros(1024)
        program = torch.export.export(Norm(), args, strict=False)
        node = next(n for n in program.graph.nodes if n.target == torch.ops.aten.native_layer_norm.default)
        inputs, candidate, outputs = ordered_layer_norm_request(node)
        self.assertEqual(tuple(n.name for n in inputs), ('x', 'w', 'b'))
        self.assertEqual(set(outputs.values()), {0, 1, 2})
        self.assertEqual(candidate.tensors[candidate.outputs[2]]['shape'], [32, 1])

    def test_binding_shares_only_constants_and_keeps_native_outputs_distinct(self):
        from tplmachine.ordered_norm_binding import append_ordered_norm

        program = build_ordered_layer_norm_plan((32, 1024))
        fragment = {'entries': {'forward': {'inputs': program.inputs, 'outputs': program.outputs,
                                            'steps': program.steps}},
                    'tensors': program.tensors, 'kernels': program.kernels}
        tensors, kernels, steps = {}, {}, []
        append_ordered_norm(fragment, ['x', 'w', 'b'], ['y1', 'm1', 'r1'], tensors, steps, kernels, 'ln1')
        append_ordered_norm(fragment, ['y1', 'w', 'b'], ['y2', 'm2', 'r2'], tensors, steps, kernels, 'ln2')
        self.assertEqual(set(kernels), set(program.kernels))
        static = sum(not step['inputs'] for step in program.steps)
        self.assertEqual(len(steps), 2 * len(program.steps) - static)
        outputs = [step['outputs'][0] for step in steps]
        self.assertEqual(len(set(outputs)), len(outputs))
        self.assertTrue({'y1', 'm1', 'r1', 'y2', 'm2', 'r2'} <= set(outputs))

    @unittest.skipUnless(torch.__version__.split('+')[0] == '2.10.0'
                         and torch.backends.cpu.get_cpu_capability() in ('AVX2', 'AVX512'),
                         'strict CPU oracle requires PyTorch 2.10 x86 FMA')
    def test_stage_order_matches_native_on_cpu(self):
        def binary(operator, a, b):
            if operator == '+':
                return a + b
            if operator == '-':
                return a - b
            if operator == '*':
                return a * b
            return a / b

        def round_fp32(number):
            return struct.unpack('f', struct.pack('f', float(number)))[0]

        shape = (1, 4, 8, 1024)
        plan = build_ordered_layer_norm_plan(shape, surrounding=True)
        rng = torch.Generator().manual_seed(613)
        x = torch.randn(shape, generator=rng)
        w, b = (torch.randn(1024, generator=rng) for _ in range(2))
        residual = torch.full_like(x, 1/128)
        values = dict(zip(plan.inputs, (x, w, b, residual)))
        for step in plan.steps:
            spec = plan.kernels[step['kernel']]
            args = [values[name] for name in step['inputs']]
            kind, attributes = spec['kind'], spec['attributes']
            if kind == 'constant':
                output = torch.full(spec['output'], round_fp32(attributes['value']), dtype=torch.float32)
            elif kind == 'fma':
                output = torch.addcmul(args[2], args[0], args[1])
            elif kind == 'layout':
                output, = args
                for operation in attributes:
                    if operation['op'] in ('reshape', 'expand'):
                        output = getattr(output, operation['op'])(operation['shape'])
                    elif operation['op'] == 'select':
                        output = output.select(operation['dim'], operation['index'])
                    else:
                        output = output.clone(memory_format=torch.contiguous_format)
            else:
                expression = attributes['expression']
                if expression == '%0':
                    output = args[0].bfloat16()
                elif expression == 'sqrt %0':
                    # Round the IEEE square root before the residual/division stages.
                    output = args[0].double().sqrt().float()
                elif expression == 'neg_f %0':
                    output = -args[0]
                elif expression == 'f1.0 / %0':
                    output = torch.ones_like(args[0]) / args[0]
                else:
                    _, operator, rhs = expression.split()
                    output = binary(operator, args[0], args[1] if rhs == '%1' else round_fp32(rhs[1:]))
            values[step['outputs'][0]] = output
        native = torch.native_layer_norm(x + residual, (1024,), w, b, 1e-5)
        for actual, expected in zip((values[name] for name in plan.outputs), (*native, native[0].bfloat16())):
            bits = torch.int16 if expected.dtype == torch.bfloat16 else torch.int32
            self.assertTrue(torch.equal(actual.view(bits), expected.view(bits)))


if __name__ == '__main__':
    unittest.main()
