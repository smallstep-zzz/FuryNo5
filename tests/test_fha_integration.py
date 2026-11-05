import unittest
from tplmachine.integrations import padded_linear_trials


class FHAIntegration(unittest.TestCase):
    def test_view_is_not_fewer_flops_or_hardware_approval(self):
        report = padded_linear_trials(4096, 4096)
        a, b = report['trials']
        self.assertFalse(report['chunk_size_applies'])
        self.assertEqual(a['arithmetic_work'], b['arithmetic_work'])
        self.assertEqual(a['logical_input_materialization_bytes'], 131072)
        self.assertEqual(b['logical_input_materialization_bytes'], 0)
        self.assertEqual(b['input_stride'][1], 0)
        self.assertFalse(b['deployable'])
        self.assertTrue(b['compiler_validation_required'])
