import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tplmachine.aten import Unsupported, lower_aten_node, plan_aten_call, plan_exported, write_plan

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'optional PyTorch not installed')
class AtenRulesTests(unittest.TestCase):
    def mm_fixture(self):
        return torch.randn(4, 8, dtype=torch.bfloat16), torch.randn(8, 6, dtype=torch.bfloat16)

    def export_mm(self):
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.mm(a, b)
        return torch.export.export(Model(), self.mm_fixture(), strict=False)

    def test_mm_metadata_does_not_execute_operator(self):
        args = self.mm_fixture()
        with patch.object(torch, 'mm', side_effect=AssertionError('must not execute')):
            candidate = plan_aten_call('aten.mm.default', args)
        self.assertEqual(candidate.output_shape, (4, 6))
        self.assertEqual(candidate.kind, 'mm')
        self.assertIn('to=to', candidate.source)
        self.assertNotIn('out=', candidate.source)
        ast.parse(candidate.source)

    def test_all_finite_candidate_rules(self):
        cases = [
            ('aten.mm.default', ((4, 8), (8, 6)), 'mm'),
            ('aten.matmul.default', ((4, 8), (8, 6)), 'mm'),
            ('aten.bmm.default', ((2, 4, 8), (2, 8, 6)), 'bmm'),
            ('aten.matmul.default', ((2, 4, 8), (2, 8, 6)), 'bmm'),
            ('aten.linear.default', ((4, 8), (6, 8)), 'linear'),
            ('aten.linear.default', ((2, 4, 8), (6, 8)), 'batch_linear'),
        ]
        for target, shapes, kind in cases:
            with self.subTest(target=target, shapes=shapes):
                args = tuple(torch.empty(s, dtype=torch.bfloat16) for s in shapes)
                candidate = plan_aten_call(target, args)
                self.assertEqual(candidate.kind, kind)
                self.assertEqual(candidate.output_shape, tuple(getattr(torch.ops.aten, target.split('.')[1]).default(*args).shape))
                ast.parse(candidate.source)

    def test_fused_bias_preserves_rounding_order(self):
        x = torch.full((2, 1), 32.25, dtype=torch.bfloat16)
        w = torch.full((3, 1), 32.25, dtype=torch.bfloat16)
        b = torch.full((3,), -1040., dtype=torch.bfloat16)
        candidate = plan_aten_call('aten.linear.default', (x, w, b))
        self.assertLess(candidate.source.index('operation.addf'), candidate.source.index('commit.typecast'))
        self.assertEqual(torch.nn.functional.linear(x, w, b)[0, 0], .0625)
        self.assertEqual((torch.nn.functional.linear(x, w) + b)[0, 0], 0.)

    def test_rejections_are_structured(self):
        a, b = self.mm_fixture()
        cases = [
            ('aten.add.Tensor', (a, a), {}, 'NO_TCL_RULE'),
            ('aten.mm.default', (a.float(), b.float()), {}, 'DTYPE_UNSUPPORTED'),
            ('aten.mm.default', (a.T, b), {}, 'NONCONTIGUOUS'),
            ('aten.mm.default', (a, b[:7]), {}, 'DIM_MISMATCH'),
            ('aten.mm.default', (a, b), {'out': a}, 'KWARGS_UNSUPPORTED'),
            ('aten.mm.default', (a,), {}, 'ARITY'),
            ('aten.matmul.default', (a[0], b), {}, 'RANK_UNSUPPORTED'),
            ('aten.matmul.default', (a[None], b[None].expand(2, -1, -1).contiguous()), {}, 'DIM_MISMATCH'),
        ]
        for target, args, kwargs, code in cases:
            with self.subTest(code=code):
                with self.assertRaises(Unsupported) as caught:
                    plan_aten_call(target, args, kwargs)
                self.assertEqual(caught.exception.code, code)

    def test_plan_bindings_gaps_and_no_overwrite(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(8, 6, dtype=torch.bfloat16))
            def forward(self, x):
                return torch.mm(x, self.w).relu()
        exported = torch.export.export(Model(), (self.mm_fixture()[0],), strict=False)
        plan = plan_exported(exported)
        self.assertEqual(plan['candidate_count'], 1)
        self.assertEqual(plan['nodes'][1]['reason_code'], 'NO_TCL_RULE')
        self.assertTrue(any(x['target'] == 'w' for x in plan['graph_input_bindings']))
        self.assertEqual(plan['npu_execution'], 'not_run')
        self.assertFalse(plan['full_graph_executable'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'plan.json'
            write_plan(exported, path)
            self.assertEqual(json.loads(path.read_text())['candidate_count'], 1)
            with self.assertRaises(FileExistsError):
                write_plan(exported, path)

    def test_output_metadata_must_agree(self):
        exported = self.export_mm()
        node = next(x for x in exported.graph.nodes if x.op == 'call_function')
        node.meta['val'] = torch.empty(2, 3, dtype=torch.bfloat16)
        with self.assertRaises(Unsupported) as caught:
            lower_aten_node(node)
        self.assertEqual(caught.exception.code, 'OUTPUT_MISMATCH')


@unittest.skipIf(torch is None, 'optional PyTorch not installed')
class AtenRuntimeTests(unittest.TestCase):
    mm_fixture = AtenRulesTests.mm_fixture
    export_mm = AtenRulesTests.export_mm

    def test_large_bound_state_rejected_before_copy_or_sdk_without_headroom(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from tplmachine.aten_runtime import optimize
        weight = torch.empty(34 * 1024**2, dtype=torch.bfloat16, device='meta')
        exported = SimpleNamespace(state_dict={'weight': weight, 'tied_weight': weight},
                                   constants={}, module=Mock())
        with patch('tplmachine.research.watchdog.memory_budget', return_value={
                'available_bytes': 100 * 1024**2, 'reserve_bytes': 20 * 1024**2}):
            with patch('tplmachine.aten_runtime.deepcopy') as copy:
                with self.assertRaises(Unsupported) as caught:
                    optimize(exported)
                self.assertEqual(caught.exception.code, 'MEMORY_BUDGET')
                copy.assert_not_called()
                exported.module.assert_not_called()

    def test_only_exact_export_metadata_guard_is_host_work(self):
        from types import SimpleNamespace
        from torch.export import _unlift
        from tplmachine.aten_runtime import _is_export_guard
        class Guard(torch.nn.Module):
            def forward(self, *args):
                pass
        class OtherGuard(Guard):
            pass
        module = torch.nn.Module()
        module.add_module('_guards_fn', Guard())
        node = SimpleNamespace(op='call_module', target='_guards_fn', users={}, kwargs={},
                               args=(SimpleNamespace(op='placeholder'),))
        with patch.object(_unlift, 'GuardsFn', Guard, create=True):
            self.assertTrue(_is_export_guard(module, node))
            module._guards_fn = OtherGuard()
            self.assertFalse(_is_export_guard(module, node))
            module._guards_fn = Guard()
            node.users = {'consumer': None}
            self.assertFalse(_is_export_guard(module, node))
    def test_cpu_reference_is_explicit_and_registration_lives(self):
        from tplmachine.aten_runtime import register_prepared_mm
        args = self.mm_fixture()
        candidate = plan_aten_call('aten.mm.default', args)
        original = torch._C._dispatch_dump_table('aten::mm')
        op = register_prepared_mm(candidate, lambda *_: self.fail('CPU reached NPU'),
                                  device='privateuseone:0', allow_cpu_reference=True)
        import gc
        gc.collect()
        torch.testing.assert_close(op(*args), torch.mm(*args), rtol=0, atol=0)
        self.assertEqual(original, torch._C._dispatch_dump_table('aten::mm'))
        self.assertTrue(torch._C._dispatch_has_kernel_for_dispatch_key(op.name(), 'PrivateUse1'))
        with self.assertRaises(Unsupported):
            op(args[0][:2], args[1])
        with self.assertRaises(Unsupported):
            op(args[0].requires_grad_(), args[1])

    def test_no_implicit_cpu_fallback(self):
        from tplmachine.aten_runtime import register_prepared_mm
        args = self.mm_fixture()
        candidate = plan_aten_call('aten.mm.default', args)
        op = register_prepared_mm(candidate, lambda *_: self.fail('CPU reached NPU'), device='privateuseone:0')
        with self.assertRaises(NotImplementedError):
            op(*args)

    def test_rewrite_deduplicates_and_releases_only_its_own_kernels(self):
        from tplmachine.aten_runtime import optimize, register_prepared_mm, _REGISTRATIONS
        args = self.mm_fixture()
        candidate = plan_aten_call('aten.mm.default', args)
        external = register_prepared_mm(candidate, lambda *_: None,
                                       device='privateuseone:0', allow_cpu_reference=True)
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.mm(a, b), torch.mm(a, b)
        exported = torch.export.export(Model(), args, strict=False)
        public_register = register_prepared_mm
        def register(candidate, execute, **kwargs):
            return public_register(candidate, execute, device='privateuseone:0',
                                   allow_cpu_reference=kwargs['allow_cpu_reference'])
        with patch('tplmachine.aten_runtime._prepare_mm', return_value=lambda *_: None) as prepare:
            with patch('tplmachine.aten_runtime.register_prepared_mm', side_effect=register):
                result = optimize(exported, allow_cpu_reference=True)
            prepare.assert_called_once()
            first, second = result(*args)
            torch.testing.assert_close(first, torch.mm(*args))
            torch.testing.assert_close(second, first)
            result(*args)
            prepare.assert_called_once()
            self.assertEqual(result.report['unique_prepared_contracts'], 1)
            self.assertEqual(result.report['npu_execution'], 'not_run')
            owned = result._names[0]
            self.assertIn(owned, _REGISTRATIONS)
            result.close()
            result.close()
            self.assertNotIn(owned, _REGISTRATIONS)
            with self.assertRaises(RuntimeError):
                torch._C._dispatch_find_schema_or_throw('tclmachine::' + owned, '')
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                result(*args)
            torch.testing.assert_close(external(*args), torch.mm(*args))

    def test_fake_tensor_metadata_uses_no_compute(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        from tplmachine.aten_runtime import register_prepared_mm
        args = self.mm_fixture()
        op = register_prepared_mm(plan_aten_call('aten.mm.default', args),
                                 lambda *_: self.fail('fake reached NPU'), device='privateuseone:0')
        with FakeTensorMode() as mode:
            output = op(*(mode.from_tensor(x) for x in args))
        self.assertEqual(tuple(output.shape), (4, 6))
        self.assertEqual(output.dtype, torch.bfloat16)

    def test_biased_linear_rewrite_fused_rounding_and_frozen_state_transport(self):
        from tplmachine.aten_runtime import optimize, register_prepared
        model = torch.nn.Linear(1, 3, dtype=torch.bfloat16).eval().requires_grad_(False)
        model.weight.fill_(32.25)
        model.bias.fill_(-1040.)
        args = (torch.full((2, 1), 32.25, dtype=torch.bfloat16),)
        exported = torch.export.export(model, args, strict=False)
        public_register = register_prepared
        def register(candidate, execute, **kwargs):
            return public_register(candidate, execute, device='privateuseone:0',
                                   allow_cpu_reference=kwargs['allow_cpu_reference'])
        with patch('tplmachine.aten_runtime._prepare_kernel', return_value=lambda *_: None) as prepare:
            with patch('tplmachine.aten_runtime.register_prepared', side_effect=register):
                with patch.object(torch.nn.Module, 'to', autospec=True, side_effect=lambda obj, *_: obj) as transport:
                    with optimize(exported, allow_cpu_reference=True) as result:
                        actual = result(*args)
                        self.assertTrue(torch.equal(actual, torch.full((2, 3), .0625, dtype=torch.bfloat16)))
                        self.assertIn('tclmachine.linear_', result.report['nodes'][0]['prepared_target'])
                        self.assertFalse(model.weight.requires_grad)
                        self.assertEqual(model.weight.device.type, 'cpu')
                        transport.assert_called_once()
            prepare.assert_called_once()

    def test_linear_no_implicit_cpu_and_batched_admission(self):
        from tplmachine.aten_runtime import register_prepared, optimize
        args = (torch.randn(2, 8, dtype=torch.bfloat16), torch.randn(6, 8, dtype=torch.bfloat16),
                torch.randn(6, dtype=torch.bfloat16))
        op = register_prepared(plan_aten_call('aten.linear.default', args),
                               lambda *_: self.fail('CPU reached NPU'), device='privateuseone:0')
        with self.assertRaises(NotImplementedError):
            op(*args)
        class Model(torch.nn.Module):
            def forward(self, a, w, b):
                return torch.nn.functional.linear(a, w, b)
        batched = (args[0][None].contiguous(), *args[1:])
        exported = torch.export.export(Model(), batched, strict=False)
        def reference_register(candidate,execute,**kwargs):
            return register_prepared(candidate,execute,device='privateuseone:0')
        with patch('tplmachine.aten_runtime._prepare_kernel') as prepare, patch('tplmachine.aten_runtime.register_prepared',side_effect=reference_register):
            with optimize(exported) as ready:
                self.assertEqual(ready.report['unique_prepared_contracts'],1)
            prepare.assert_called_once()

    def test_failed_preparation_releases_earlier_registrations(self):
        from tplmachine.aten_runtime import optimize, register_prepared_mm, _REGISTRATIONS
        class Model(torch.nn.Module):
            def forward(self, a, b, c):
                return torch.mm(torch.mm(a, b), c)
        args = (*self.mm_fixture(), torch.randn(6, 2, dtype=torch.bfloat16))
        exported = torch.export.export(Model(), args, strict=False)
        public_register = register_prepared_mm
        def register(candidate, execute, **kwargs):
            return public_register(candidate, execute, device='privateuseone:0')
        before = set(_REGISTRATIONS)
        with patch('tplmachine.aten_runtime._prepare_mm', side_effect=[lambda *_: None, RuntimeError('compile failed')]):
            with patch('tplmachine.aten_runtime.register_prepared_mm', side_effect=register):
                with self.assertRaisesRegex(RuntimeError, 'compile failed'):
                    optimize(exported)
        self.assertEqual(set(_REGISTRATIONS), before)

    def test_unsupported_graph_fails_before_sdk_preparation(self):
        from tplmachine.aten_runtime import optimize
        class Model(torch.nn.Module):
            def forward(self, a, b):
                return torch.mm(a, b).relu()
        exported = torch.export.export(Model(), self.mm_fixture(), strict=False)
        with patch('tplmachine.aten_runtime._prepare_mm') as prepare:
            with self.assertRaises(Unsupported):
                optimize(exported)
            prepare.assert_not_called()


if __name__ == '__main__':
    unittest.main()
