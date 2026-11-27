import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tplmachine.research.core_aten import snapshot
from tplmachine.research.core_aten_probe import probe


class CoreAtenProbeTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            from fxbx import ExecutionFXB  # noqa: F401
        except ImportError as exc:
            self.skipTest(str(exc))
        self.torch = torch
        self.baseline = snapshot()

    def test_exact_add_prefers_non_scalar_cpu_input(self):
        torch = self.torch
        reference = SimpleNamespace(
            name='add',
            supported_dtypes=lambda device: {torch.float32},
            sample_inputs=lambda *args, **kwargs: iter([
                SimpleNamespace(input=torch.tensor(1.), args=(torch.tensor(1.),), kwargs={}),
                SimpleNamespace(input=torch.ones(3, 5), args=(torch.ones(3, 5),), kwargs={}),
            ]),
        )
        with patch('tplmachine.research.core_aten_probe.opinfo_index', return_value={'add': [reference]}):
            result = probe(self.baseline, dtypes=('float32',), selected=('aten.add.Tensor',))
        row, = result['operators']
        case, = row['cases']
        self.assertEqual(row['status'], 'metadata_admitted')
        self.assertEqual(case['inputs'][0]['shape'], [3, 5])
        self.assertTrue(case['planned_kernels'])
        self.assertEqual(case['captured_targets'], ['aten.add.Tensor'])
        self.assertEqual(result['npu_execution'], 'not_run')

    def test_training_and_rewritten_capture_are_reported_without_admission(self):
        with patch('tplmachine.research.core_aten_probe.opinfo_index', return_value={}):
            result = probe(self.baseline, dtypes=('float32',), selected=(
                'aten.sym_size.int', 'aten.convolution_backward.default', 'aten._native_batch_norm_legit.no_stats',
            ))
        statuses = {row['operator']: row['status'] for row in result['operators']}
        self.assertEqual(statuses, {
            'aten.sym_size.int': 'capture_rewritten',
            'aten.convolution_backward.default': 'excluded_training_only',
            'aten._native_batch_norm_legit.no_stats': 'requires_training_attributes',
        })

    def test_full_registry_keeps_same_core_metadata(self):
        registry = snapshot(include_noncore=True)
        self.assertGreater(registry['operator_count'], self.baseline['operator_count'])
        self.assertEqual(
            [{k: v for k, v in row.items() if k != 'core'} for row in registry['operators'] if row['core']],
            self.baseline['operators'],
        )
