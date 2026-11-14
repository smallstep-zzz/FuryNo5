import unittest

from tplmachine.rowwise_pointwise import rowwise_geometry
from tplmachine.tcl_layout import _strides


def spec(shape):
    return {'shape': list(shape), 'stride': list(_strides(shape)), 'dtype': 'float32'}


class RowwisePointwiseTests(unittest.TestCase):
    def test_matches_row_broadcast_and_last_axis_sum_with_tail(self):
        x, means = spec((4, 145, 384)), spec((4, 145, 1))
        self.assertEqual(rowwise_geometry([x, means], {'operation': 'sub'}), (580, 384))
        self.assertEqual(rowwise_geometry([x], {'operation': 'sum', 'attributes': {
            'dims': [-1], 'keepdim': True}}, reduction=True), (580, 1))

    def test_leaves_other_broadcast_and_reduction_axes_alone(self):
        x = spec((4, 145, 384))
        self.assertIsNone(rowwise_geometry([x, spec((1, 145, 384))], {'operation': 'sub'}))
        self.assertIsNone(rowwise_geometry([x], {'operation': 'sum', 'attributes': {
            'dims': [1], 'keepdim': True}}, reduction=True))

    def test_preserves_shared_channel_vector_and_dense_binary_geometry(self):
        x, channel = spec((580, 384)), spec((384,))
        self.assertEqual(rowwise_geometry([channel, x], {'operation': 'mul'}), (580, 384))
        self.assertEqual(rowwise_geometry([x, x], {'operation': 'add'}), (580, 384))
        self.assertIsNone(rowwise_geometry([x, spec((580, 192))], {'operation': 'add'}))
