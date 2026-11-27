import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('coarse_capture_threads',
    Path(__file__).parent/'hardware/build_coarse_bundle.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CaptureThreadsTests(unittest.TestCase):
    def test_only_opted_in_sdk_compile_rejections_can_continue(self):
        class UnsupportedOpError(Exception):pass
        error=UnsupportedOpError('retained compiler rejection')
        self.assertTrue(module.retainable_compile_error(error,'compile:block0',True))
        for phase in ('prepare:block0','reuse:block0','preflight'):
            self.assertFalse(module.retainable_compile_error(error,phase,True))
        self.assertFalse(module.retainable_compile_error(error,'compile:block0',False))
        for error in (ValueError('checksum'),OSError('disk full'),RuntimeError('unknown'),MemoryError()):
            self.assertFalse(module.retainable_compile_error(error,'compile:block0',True))

    def test_legacy_and_recorded_thread_counts(self):
        self.assertEqual(module.captured_cpu_threads({}), 2)
        for value in (1, 8, 16):
            self.assertEqual(module.captured_cpu_threads({'cpu_threads': value}), value)

    def test_invalid_receipts_do_not_change_cpu_execution(self):
        for value in (True, False, 0, 17, 8.0, '8', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                module.captured_cpu_threads({'cpu_threads': value})
