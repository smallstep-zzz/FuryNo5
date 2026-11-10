"""Static layout planning tests; actual EDF/NPU acceptance is a separate gate."""
import unittest
from tplmachine.tcl_layout import build_layout


class StaticLayout(unittest.TestCase):
    def test_composed_unsqueeze_expand_slice_preserves_dtype(self):
        for dtype in ('bf16', 'f32', 'i32'):
            program = build_layout((4, 8), dtype, [
                {'op': 'unsqueeze', 'dim': 0},
                {'op': 'expand', 'shape': (2, 4, 8)},
                {'op': 'slice', 'dim': 1, 'start': 1, 'end': 3}])
            self.assertEqual(program.output_shape, (2, 2, 8))
            self.assertEqual(program.output_stride, (16, 8, 1))
            self.assertEqual(program.dtype, dtype)
            self.assertIn('broadcast_to=', program.dsl)
            self.assertNotIn('ve.exec', program.dsl)
            self.assertIn('aliasing_not_preserved', program.storage_contract)

    def test_select_permute_and_inferred_reshape(self):
        program = build_layout((2, 4, 8), 'int32', [
            {'op': 'select', 'dim': 0, 'index': -1},
            {'op': 'permute', 'dims': (1, 0)},
            {'op': 'reshape', 'shape': (2, -1)}, {'op': 'clone'}])
        self.assertEqual(program.output_shape, (2, 16))
        self.assertEqual(program.dtype, 'i32')
        self.assertIn('slice(value, A0, 1)', program.dsl)

    def test_view_requires_logical_contiguity_and_clone_does_not_prove_it(self):
        for prefix in ([{'op': 'permute', 'dims': (1, 0)}],
                       [{'op': 'permute', 'dims': (1, 0)}, {'op': 'clone'}],
                       [{'op': 'unsqueeze', 'dim': 0}, {'op': 'expand', 'shape': (2, 4, 8)}],
                       [{'op': 'slice', 'dim': 1, 'start': 1, 'end': 4}]):
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, 'proven logical contiguous'):
                build_layout((4, 8), 'bf16', prefix + [{'op': 'view', 'shape': (-1,)}])
        program = build_layout((4, 8), 'bf16', [
            {'op': 'permute', 'dims': (1, 0)}, {'op': 'contiguous'},
            {'op': 'view', 'shape': (2, -1)}])
        self.assertTrue(program.logical_contiguous)
        self.assertEqual(program.output_shape, (2, 16))
        inverse = build_layout((4, 8), 'bf16', [
            {'op': 'permute', 'dims': (1, 0)}, {'op': 'permute', 'dims': (1, 0)},
            {'op': 'view', 'shape': (2, -1)}])
        self.assertTrue(inverse.logical_contiguous)

    def test_invalid_shapes_attributes_and_unsupported_stride_fail_closed(self):
        for operations in ([{'op': 'expand', 'shape': (2, 4)}],
                           [{'op': 'slice', 'dim': 0, 'step': 2}],
                           [{'op': 'slice', 'dim': 0, 'start': 1, 'end': 1}],
                           [{'op': 'reshape', 'shape': (-1, -1)}],
                           [{'op': 'permute', 'dims': (0, 0)}],
                           [{'op': 'unsqueeze', 'dim': True}],
                           [{'op': 'clone', 'memory_format': 'channels_last'}]):
            with self.subTest(operations=operations), self.assertRaises(ValueError):
                build_layout((4, 8), 'bf16', operations)
        with self.assertRaisesRegex(ValueError, 'without casts'):
            build_layout((4, 8), 'float64', [])


if __name__ == '__main__':
    unittest.main()
