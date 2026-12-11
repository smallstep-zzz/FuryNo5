import unittest
from unittest.mock import patch
import furyno5


class PublicNameTests(unittest.TestCase):
    def test_explicit_api_delegates_without_replacing_legacy(self):
        with patch('furyno5.aten_runtime.prepare_model',return_value='prepared') as fn:
            self.assertEqual(furyno5.optimize('model',example_inputs=[1,2]),'prepared')
        fn.assert_called_once_with('model',(1,2),device='furiosa:0')

    def test_no_cpu_fallback_option(self):
        with self.assertRaisesRegex(ValueError,'fallback'):
            furyno5.optimize('model',example_inputs=(),fallback='cpu')
