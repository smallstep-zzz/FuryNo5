"""Process lifetime and failure evidence tests; no mock is NPU evidence."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tplmachine.compile_job import compile_job, run_compiler
from tplmachine.edf_export import EDFExportError


class CompileJobTests(unittest.TestCase):
    def test_rejection_retains_full_source_log_and_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            source = 'original source'
            def reject(command, *, log, **kwargs):
                log.write(b'A' * 9000 + b'Inconsistent tensor group offsets')
                return 1
            with patch('tplmachine.compile_job.run_compiler', side_effect=reject):
                with self.assertRaises(EDFExportError) as error:
                    compile_job(source, {'inputs': []}, {'revision': 'r1'}, directory, ())
            receipts = list(Path(directory).rglob('result.json'))
            self.assertEqual(len(receipts), 1)
            row = json.loads(receipts[0].read_text())
            self.assertEqual(row['status'], 'compiler_rejected')
            self.assertEqual(row['context']['revision'], 'r1')
            self.assertEqual((receipts[0].parent / 'source.tc').read_text(), source)
            self.assertGreater((receipts[0].parent / 'compile.log').stat().st_size, 9000)
            self.assertIn(str(receipts[0]), str(error.exception))

    def test_only_known_positive_exit_rejections_are_cacheable(self):
        for code, message, expected in ((1, 'Compilation failed: Inconsistent tensor group offsets for T1 and T2', True),
                                        (-9, 'Compilation failed: Inconsistent tensor group offsets for T1 and T2', False),
                                        (1, 'allocation failed', False)):
            with tempfile.TemporaryDirectory() as directory:
                def fail(command, *, log, **kwargs):
                    log.write(message.encode())
                    return code
                with patch('tplmachine.compile_job.run_compiler', side_effect=fail):
                    with self.assertRaises(EDFExportError) as error:
                        compile_job('src', {}, {}, directory, ())
                self.assertEqual(error.exception.deterministic, expected)

    def test_timeout_is_transient_and_retry_records_a_new_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('tplmachine.compile_job.run_compiler', side_effect=subprocess.TimeoutExpired('tcc', 1)):
                for _ in range(2):
                    with self.assertRaises(EDFExportError) as error:
                        compile_job('src', {}, {}, directory, ())
                    self.assertEqual(error.exception.code, 'TCL_COMPILE_TIMEOUT')
            rows = [json.loads(p.read_text()) for p in Path(directory).rglob('result.json')]
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row['status'] == 'timeout' for row in rows))

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux process groups')
    def test_deadline_kills_child_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            pidfile = Path(directory) / 'child.pid'
            code = ('import subprocess,sys,time; from pathlib import Path; '
                    'p=subprocess.Popen([sys.executable,"-c","import time,signal; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(60)"]); '
                    'Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(60)')
            with (Path(directory) / 'log').open('wb') as log:
                with self.assertRaises(subprocess.TimeoutExpired):
                    run_compiler([sys.executable, '-c', code, str(pidfile)], log=log,
                                 env=dict(os.environ), timeout=1)
            import time
            stat = Path('/proc') / pidfile.read_text() / 'stat'
            for _ in range(100):
                if not stat.exists() or stat.read_text().rsplit(') ', 1)[1].split()[0] == 'Z':
                    break
                time.sleep(.01)
            else:
                self.fail('Compiler child survived the deadline')

    def test_invalid_deadline_never_spawns(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {'FURYNO5_COMPILE_TIMEOUT_S': 'nan'}):
            with patch('tplmachine.compile_job.run_compiler') as run:
                with self.assertRaises(ValueError):
                    compile_job('src', {}, {}, directory, ())
                run.assert_not_called()


class CompileDeadlineDefaults(unittest.TestCase):
    def test_no_limit_by_default_and_for_zero_or_none(self):
        for value in (None, '0', 'none', ''):
            env = {} if value is None else {'FURYNO5_COMPILE_TIMEOUT_S': value}
            with self.subTest(value=value), tempfile.TemporaryDirectory() as directory, \
                    patch.dict(os.environ, env, clear=False):
                if value is None:
                    os.environ.pop('FURYNO5_COMPILE_TIMEOUT_S', None)
                with patch('tplmachine.compile_job.run_compiler', side_effect=RuntimeError('stop')) as run:
                    with self.assertRaises(RuntimeError):
                        compile_job('src', {}, {}, directory, ())
                    self.assertIsNone(run.call_args.kwargs['timeout'])
