import unittest

try:
    import torch
except ImportError:
    torch = None

from tplmachine.vision_normalization import normalize_vision_inference


@unittest.skipIf(torch is None, 'optional PyTorch')
class VisionNormalizationTests(unittest.TestCase):
    def capture(self, model, value):
        return torch.export.export(model.eval().requires_grad_(False), (value,), strict=False)

    def test_eval_batch_norm_tuple_value_and_global_mean_use_existing_rules(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([.625, -1.25, 2.]))
                self.bias = torch.nn.Parameter(torch.tensor([.5, -.125, 1.]))
                self.register_buffer('running_mean', torch.tensor([.5, -.25, 1.]))
                self.register_buffer('running_var', torch.tensor([.5, 2., 1.25]))

            def forward(self, x):
                y = torch.ops.aten._native_batch_norm_legit_no_training.default(
                    x, self.weight, self.bias, self.running_mean, self.running_var, .1, 1e-5)[0]
                return y, torch.nn.functional.adaptive_avg_pool2d(y, (1, 1))

        generator = torch.Generator().manual_seed(372)
        for dtype in (torch.bfloat16, torch.float32):
            model = Model().to(dtype)
            value = torch.randn(2, 3, 7, 9, generator=generator).to(dtype)
            original = self.capture(model, value)
            lowered = normalize_vision_inference(original)
            targets = {str(node.target) for node in lowered.graph.nodes if node.op == 'call_function'}
            self.assertIn('aten.mean.dim', targets)
            self.assertIn('aten.rsqrt.default', targets)
            self.assertFalse(any('batch_norm' in target or 'getitem' in target or 'empty' in target
                                 for target in targets))
            for x in (value, value.flip(-1), value + .25):
                expected = model(x)
                actual = lowered.module()(x)
                torch.testing.assert_close(actual, expected, atol=2e-6,
                                           rtol=1 / 128 if dtype == torch.bfloat16 else 2e-6)
                self.assertEqual(tuple(actual[0].stride()), tuple(expected[0].stride()))
                self.assertEqual(tuple(actual[1].stride()), tuple(expected[1].stride()))

    def test_composite_eval_nonaffine_batch_norm_uses_same_rewrite(self):
        model = torch.nn.BatchNorm2d(4, affine=False)
        value = torch.randn(1, 4, 7, 9, generator=torch.Generator().manual_seed(373))
        original = self.capture(model, value)
        lowered = normalize_vision_inference(original)
        self.assertFalse(any('batch_norm' in str(node.target) for node in lowered.graph.nodes))
        torch.testing.assert_close(lowered.module()(value), model(value), atol=2e-6, rtol=2e-6)

    def test_eval_flag_removes_schema_only_mutation_before_functionalization(self):
        from tplmachine.graph_capture import capture_for_export
        from torch.export.graph_signature import OutputKind

        class Eval(torch.nn.Module):
            def forward(self, x, running_mean, running_var):
                return torch.ops.aten._native_batch_norm_legit.default(
                    x, None, None, running_mean, running_var, False, .1, 1e-5)[0]

        model = Eval()
        for shape in ((2, 3), (2, 3, 6), (2, 3, 4, 6)):
            with self.subTest(shape=shape):
                x, mean, variance = torch.randn(shape), torch.zeros(3), torch.ones(3)
                exported = capture_for_export(model, (x, mean, variance))
                self.assertTrue(all(spec.kind == OutputKind.USER_OUTPUT for spec in exported.graph_signature.output_specs))
                torch.testing.assert_close(exported.module()(x, mean, variance), model(x, mean, variance), atol=0, rtol=0)
                lowered = normalize_vision_inference(exported)
                self.assertIn('aten.rsqrt.default', {str(node.target) for node in lowered.graph.nodes})
                self.assertTrue(torch.equal(mean, torch.zeros(3)))
                self.assertTrue(torch.equal(variance, torch.ones(3)))

    def test_tiny_epsilon_keeps_the_original_operation(self):
        model = torch.nn.BatchNorm2d(4, eps=1e-45)
        value = torch.ones(1, 4, 7, 9)
        original = self.capture(model, value)
        self.assertIs(normalize_vision_inference(original), original)

    def test_auxiliary_outputs_remain_observable(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer('mean', torch.zeros(3))
                self.register_buffer('var', torch.ones(3))

            def forward(self, x):
                return torch.ops.aten._native_batch_norm_legit_no_training.default(
                    x, None, None, self.mean, self.var, .1, 1e-5)

        exported = self.capture(Model(), torch.ones(1, 3, 4, 5))
        self.assertIs(normalize_vision_inference(exported), exported)

    def test_training_batch_norm_and_other_pool_geometry_are_untouched(self):
        value = torch.ones(2, 3, 4, 5)
        training = torch.nn.BatchNorm2d(3).train().requires_grad_(False)
        exported = torch.export.export(training, (value,), strict=False)
        self.assertIs(normalize_vision_inference(exported), exported)
        for output_size, source in (((2, 2), value), ((1, 1), value.contiguous(memory_format=torch.channels_last))):
            exported = self.capture(torch.nn.AdaptiveAvgPool2d(output_size), source)
            self.assertIs(normalize_vision_inference(exported), exported)

    def test_global_average_keeps_exact_cpu_result(self):
        for dtype in (torch.bfloat16, torch.float32):
            x = torch.randn(2, 4, 7, 11, generator=torch.Generator().manual_seed(374)).to(dtype)
            model = torch.nn.AdaptiveAvgPool2d((1, 1))
            lowered = normalize_vision_inference(self.capture(model, x))
            torch.testing.assert_close(lowered.module()(x), model(x), atol=0., rtol=0.)

    def test_divisible_adaptive_pool_reuses_window_mean(self):
        value = torch.arange(144, dtype=torch.float32).reshape(2, 2, 6, 6)
        model = torch.nn.AdaptiveAvgPool2d((2, 3))
        lowered = normalize_vision_inference(self.capture(model, value))
        self.assertTrue(any(node.target == torch.ops.aten.mean.dim for node in lowered.graph.nodes))
        torch.testing.assert_close(lowered.module()(value), model(value), atol=0, rtol=0)

    def test_nested_graphs_are_left_for_their_own_capture_rules(self):
        exported = self.capture(torch.nn.AdaptiveAvgPool2d((1, 1)), torch.ones(1, 3, 4, 5))
        exported.graph_module.add_module('branch_graph', torch.fx.symbolic_trace(torch.nn.Identity()))
        output = next(node for node in exported.graph.nodes if node.op == 'output')
        with exported.graph.inserting_before(output):
            exported.graph.get_attr('branch_graph')
        self.assertIs(normalize_vision_inference(exported), exported)
