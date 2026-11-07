import unittest
from unittest.mock import patch
import tclmachine


class PublicNameTests(unittest.TestCase):
    def test_explicit_api_delegates_without_replacing_legacy(self):
        with patch('tplmachine.aten_runtime.prepare_model',return_value='prepared') as fn:
            self.assertEqual(tclmachine.optimize('model',example_inputs=[1,2]),'prepared')
        fn.assert_called_once_with('model',(1,2),device='furiosa:0')

    def test_no_cpu_fallback_option(self):
        with self.assertRaisesRegex(ValueError,'fallback'):
            tclmachine.optimize('model',example_inputs=(),fallback='cpu')
