from pathlib import Path
import tempfile
import unittest
from tplmachine.fxb_export.native_detector_adapter import Adapter


class DetectorInputTests(unittest.TestCase):
    def test_invalid_options_are_rejected_without_loading_or_running_a_model(self):
        adapter=Adapter.__new__(Adapter);adapter.config={'queries':300}
        with tempfile.TemporaryDirectory() as folder:
            image=Path(folder)/'input.png';image.write_bytes(b'input existence fixture')
            value={'image':str(image)}
            self.assertEqual(adapter.validate_predict_inputs(value)['top_k'],300)
            for extra in ({'threshold':True},{'threshold':float('nan')},{'threshold':1.1},
                          {'top_k':0},{'top_k':301},{'top_k':True},{'unrecognized':1}):
                with self.subTest(extra=extra),self.assertRaises(ValueError):
                    adapter.validate_predict_inputs(dict(value,**extra))
            self.assertEqual(adapter.validate_predict_inputs(value)['threshold'],.3)
