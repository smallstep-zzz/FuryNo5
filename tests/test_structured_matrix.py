import itertools
import json
from math import prod
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from tplmachine.structured_matrix import (
    build_structured, compile_structured, condition_template, matrix_condition,
    numeric_masked_fill_request, structured_request,
)
from tplmachine.tcl_layout import _strides


def spec(shape=(3, 5), dtype='float32', stride=None):
    return {'shape': list(shape), 'dtype': dtype, 'stride': list(_strides(shape) if stride is None else stride)}


class StructuredMatrixTests(unittest.TestCase):
    @unittest.skipIf(torch is None, 'optional PyTorch')
    def test_numeric_masked_fill_preserves_nonzero_truth_and_requires_closed_edges(self):
        from tplmachine.graph_capture import capture_for_export

        class Mask(torch.nn.Module):
            def __init__(self, escapes=False):
                super().__init__()
                self.escapes = escapes

            def forward(self, x, mask):
                hidden = ~mask.bool()
                y = x.masked_fill(hidden, -1e4)
                return (y, hidden) if self.escapes else y

        args = (torch.tensor([[1., float('inf'), -0.]]), torch.tensor([[0, -2, 1]], dtype=torch.int32))
        for escapes in (False, True):
            ep = capture_for_export(Mask(escapes), args)
            node = next(n for n in ep.graph.nodes if str(n.target) == 'aten.masked_fill.Scalar')
            if escapes:
                with self.assertRaisesRegex(ValueError, 'escape'):
                    numeric_masked_fill_request(node)
                continue
            operands, attrs, consumed = numeric_masked_fill_request(node)
            self.assertEqual(len(consumed), 2)
            self.assertEqual([n.op for n in operands], ['placeholder', 'placeholder'])
            program = build_structured([spec((1, 3)), spec((1, 3), 'int32')], attrs)
            self.assertIn('if %1 != i0 { %0 } else { f-10000.0 }', program.dsl)

    def test_row_template_is_bounded_for_triangles_and_rectangular_eye(self):
        for operation in ('tril', 'triu', 'eye'):
            sizes, lines = condition_template(operation, 128, 7, -2)
            self.assertEqual(sizes['R'], 128)
            self.assertEqual(sum(line.startswith('    row') for line in lines), 128)
            self.assertNotIn('/bool', '\n'.join(lines))
            self.assertTrue(all(size > 0 for size in sizes.values()))
        for rows, columns, diagonal in ((129, 3, 0), (3, 129, 0), (0, 3, 0),
                                        (True, 3, 0), (3, 4, True), (3, 4, 1.5), (3, 4, 1 << 63)):
            with self.assertRaises(ValueError):condition_template('tril', rows, columns, diagonal)

    def test_numeric_triangles_use_float_select_without_arithmetic_masking(self):
        for operation, dtype in itertools.product(('tril', 'triu'), ('bfloat16', 'float32')):
            program = build_structured([spec((1, 16, 1, 64, 64), dtype)], {'operation': operation, 'diagonal': -1})
            self.assertEqual(program.shape, (1, 16, 1, 64, 64))
            self.assertEqual(program.dtype, dtype)
            self.assertIn('if %1 != i0 { %0 } else { f0.0 }', program.dsl)
            self.assertNotIn('%0 *', program.dsl)
            self.assertNotIn('/bool', program.dsl)

    def test_exact_inf_select_and_static_eye_have_strict_json_contracts(self):
        for value, literal in ((-float('inf'), 'f-inf'), (float('inf'), 'finf'), (0., 'f0.0'), (-0., 'f-0.0')):
            attrs = {'operation': 'masked_fill', 'triangle': 'triu', 'diagonal': 1, 'value': value}
            program = build_structured([spec()], attrs)
            self.assertIn('if %1 != i0 { '+literal+' } else { %0 }', program.dsl)
            with patch('tplmachine.tcl_compiler.compile_source', return_value=SimpleNamespace(contract='token')) as compile:
                self.assertEqual(compile_structured([spec()], attrs), 'token')
            json.dumps(compile.call_args.args[1], allow_nan=False)
        with patch('tplmachine.tcl_compiler.compile_source', return_value=SimpleNamespace(contract='constant')) as compile:
            self.assertEqual(compile_structured([], {'operation': 'eye', 'shape': [64, 64], 'dtype': 'float32'}, artifact_root='private'), 'constant')
        contract = compile.call_args.args[1]
        self.assertEqual(contract['inputs'], [])
        self.assertEqual(contract['source_identity']['operation'], 'prepared_constant')
        self.assertEqual(contract['execution_kind'], 'static_value_preparation')
        self.assertEqual(compile.call_args.kwargs, {'artifact_root': 'private'})

    def test_shape_stride_precision_diagonal_and_working_set_guards(self):
        invalid = [([], {'operation': 'tril'}), ([spec(dtype='int32')], {'operation': 'tril'}),
                   ([spec(dtype='float16')], {'operation': 'tril'}),
                   ([spec((4,))], {'operation': 'tril'}), ([spec((1,)*6)], {'operation': 'tril'}),
                   ([spec((3, 129))], {'operation': 'tril'}),
                   ([spec(stride=(1, 3))], {'operation': 'tril'}),
                   ([spec() | {'stride': [5]}], {'operation': 'tril'}),
                   ([spec() | {'stride': [True, 1]}], {'operation': 'tril'}),
                   ([spec()], {'operation': 'tril', 'diagonal': True}),
                   ([spec()], {'operation': 'triu', 'diagonal': 0, 'out': None}),
                   ([spec()], {'operation': 'masked_fill', 'triangle': 'dynamic', 'diagonal': 0, 'value': 0}),
                   ([spec()], {'operation': 'masked_fill', 'triangle': 'triu', 'diagonal': 0}),
                   ([spec()], {'operation': 'masked_fill', 'triangle': 'triu', 'diagonal': 0, 'value': .1}),
                   ([spec(dtype='bfloat16')], {'operation': 'masked_fill', 'triangle': 'triu', 'diagonal': 0, 'value': 257}),
                   ([spec()], {'operation': 'masked_fill', 'triangle': 'triu', 'diagonal': 0, 'value': float('nan')}),
                   ([spec()], {'operation': 'masked_fill', 'triangle': 'triu', 'diagonal': 0, 'value': True}),
                   ([spec()], {'operation': 'eye', 'shape': [3, 5], 'dtype': 'float32'}),
                   ([], {'operation': 'eye', 'shape': [3, 5], 'dtype': 'bool'})]
        for specs, attrs in invalid:
            with self.subTest(specs=specs, attrs=attrs), self.assertRaises(ValueError):build_structured(specs, attrs)
        with self.assertRaisesRegex(ValueError, '128 MiB'):
            build_structured([spec((1025, 128, 128))], {'operation': 'tril'})

    @unittest.skipIf(torch is None, 'optional PyTorch')
    def test_coordinate_select_matches_torch_with_nan_inf_signed_zero_and_diagonals(self):
        for rank, dtype, diagonal, operation in itertools.product(range(2, 6), (torch.bfloat16, torch.float32), (-8, -1, 0, 2, 8), ('tril', 'triu')):
            shape = (2,)*(rank-2)+(3, 5)
            x = torch.arange(prod(shape)).reshape(shape).to(dtype)
            x.reshape(-1)[:4] = torch.tensor([float('nan'), float('inf'), -float('inf'), -0.], dtype=dtype)
            condition = torch.tensor([[matrix_condition(operation, r, c, diagonal) for c in range(5)] for r in range(3)])
            expected = getattr(torch, operation)(x, diagonal)
            selected = torch.where(condition, x, torch.zeros([], dtype=dtype))
            bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
            self.assertTrue(torch.equal(selected.view(bits), expected.view(bits)))
            program = build_structured([spec(shape, str(dtype).removeprefix('torch.'))], {'operation': operation, 'diagonal': diagonal})
            self.assertEqual(program.shape, tuple(expected.shape))
        for shape in ((1, 1), (3, 5), (5, 3)):
            condition = torch.tensor([[matrix_condition('eye', r, c) for c in range(shape[1])] for r in range(shape[0])])
            self.assertTrue(torch.equal(condition.float(), torch.eye(*shape)))

    @unittest.skipIf(torch is None, 'optional PyTorch')
    def test_requests_prove_literal_mask_and_only_consume_closed_static_nodes(self):
        class Mask(torch.nn.Module):
            def __init__(self, escape=False):super().__init__();self.escape=escape
            def forward(self, x):
                mask=torch.ones(3, 5, dtype=torch.bool).triu(1)
                result=x.masked_fill(mask, -float('inf'))
                return (result, mask) if self.escape else result
        for escape in (False, True):
            ep=torch.export.export(Mask(escape), (torch.empty(2, 3, 5),), strict=False)
            root=next(n for n in ep.graph.nodes if str(n.target)=='aten.masked_fill.Scalar')
            operands,attrs,consumed=structured_request(root)
            self.assertEqual(operands, [root.args[0]])
            self.assertEqual(attrs, {'operation': 'masked_fill', 'triangle': 'triu', 'diagonal': 1, 'value': '-inf'})
            self.assertEqual(len(consumed), 0 if escape else 2)
        class Dynamic(torch.nn.Module):
            def forward(self, x, mask):return x.masked_fill(mask, 0.)
        ep=torch.export.export(Dynamic(), (torch.empty(2, 3, 5), torch.empty(3, 5, dtype=torch.bool)), strict=False)
        root=next(n for n in ep.graph.nodes if str(n.target)=='aten.masked_fill.Scalar')
        with self.assertRaisesRegex(ValueError, 'dynamic boolean'):structured_request(root)

    @unittest.skipIf(torch is None, 'optional PyTorch')
    def test_eye_and_numeric_requests_preserve_output_contract_and_reject_mismatch(self):
        class Model(torch.nn.Module):
            def forward(self, x):return x.tril(-1), x.triu(2), torch.eye(3, 5, dtype=x.dtype)
        ep=torch.export.export(Model(), (torch.empty(2, 3, 5),), strict=False)
        for node in ep.graph.nodes:
            if node.op != 'call_function':continue
            operands,attrs,consumed=structured_request(node)
            self.assertFalse(consumed)
            if attrs['operation']=='eye':self.assertEqual(operands, [])
            node.meta['val']=torch.empty(2, 2)
            with self.assertRaisesRegex(ValueError, 'metadata'):structured_request(node)

    @unittest.skipIf(torch is None, 'optional PyTorch')
    def test_request_rejects_duplicate_attributes_and_unproven_literal_mask_dtype(self):
        class Model(torch.nn.Module):
            def forward(self, x):return x.masked_fill(torch.ones(3, 5, dtype=torch.bool).triu(1), 0.)
        ep=torch.export.export(Model(), (torch.empty(2, 3, 5),), strict=False)
        root=next(n for n in ep.graph.nodes if str(n.target)=='aten.masked_fill.Scalar')
        root.kwargs={'value': 0.}
        with self.assertRaisesRegex(ValueError, 'duplicate'):structured_request(root)
        root.kwargs={}
        triangle=root.args[1];triangle.kwargs={'diagonal': 1}
        with self.assertRaisesRegex(ValueError, 'duplicate'):structured_request(root)
        triangle.kwargs={}
        ones=triangle.args[0];ones.kwargs=dict(ones.kwargs, dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, 'boolean ones'):structured_request(root)


if __name__ == '__main__':
    unittest.main()
