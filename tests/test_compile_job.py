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
                                        (1, 'Compilation failed: while lowering vector_contract_y', True),
                                        (1, 'Compilation failed: EdgeIndex(0) has empty transition cost table', True),
                                        (1, 'Compilation failed: compile memory budget exceeded (52000000000 > 40000000000 bytes)', True),
                                        (1, 'Compilation failed: compile time budget exceeded (612 > 600 s)', True),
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


class CompileMemoryBudget(unittest.TestCase):
    def test_host_guard_stops_only_the_owned_worker_without_reboot(self):
        from unittest.mock import Mock
        from tplmachine.compile_job import MEMORY_EXCEEDED
        child=Mock(pid=123456)
        child.wait.side_effect=[subprocess.TimeoutExpired('worker',1),-9]
        with tempfile.TemporaryFile() as log, \
                patch('tplmachine.compile_job._cgroup_memory',side_effect=[(10,100),(80,100)]), \
                patch('tplmachine.compile_job.subprocess.Popen',return_value=child), \
                patch('tplmachine.compile_job.os.killpg') as kill:
            result=run_compiler(['worker'],log=log,env={},timeout=None,memory_limit=0,
                                split_seconds=0,cgroup_memory_limit=77)
            log.seek(0);self.assertIn(MEMORY_EXCEEDED,log.read().decode())
        self.assertEqual(result,1)
        kill.assert_called_once_with(child.pid,__import__('signal').SIGKILL)

    def test_host_admission_failure_never_starts_or_attributes_a_compiler(self):
        with tempfile.TemporaryFile() as log, \
                patch('tplmachine.compile_job._cgroup_memory',return_value=(80,100)), \
                patch('tplmachine.compile_job.subprocess.Popen') as spawn:
            result=run_compiler(['worker'],log=log,env={},timeout=None,cgroup_memory_limit=77)
            log.seek(0);self.assertIn('admission denied',log.read().decode())
        self.assertEqual(result,1);spawn.assert_not_called()

    @unittest.skipUnless(os.path.isdir('/proc/self'), 'needs Linux /proc')
    def test_compiler_over_its_memory_budget_is_stopped_and_reported(self):
        import io, sys
        from tplmachine.compile_job import MEMORY_EXCEEDED, run_compiler
        grow = 'import time\nx = b"\\x01" * 200_000_000\ntime.sleep(30)'  # written pages count as resident
        with tempfile.TemporaryFile() as log:
            code = run_compiler([sys.executable, '-c', grow], log=log, env=dict(os.environ), timeout=60,
                                memory_limit=50_000_000)
            log.seek(0)
            text = log.read().decode()
        self.assertEqual(code, 1)
        self.assertIn(MEMORY_EXCEEDED, text)

    def test_compiler_over_its_time_budget_is_stopped_and_reported(self):
        import sys
        from tplmachine.compile_job import TIME_EXCEEDED, run_compiler
        with tempfile.TemporaryFile() as log:
            code = run_compiler([sys.executable, '-c', 'import time; time.sleep(30)'], log=log, env=dict(os.environ),
                                timeout=60, memory_limit=0, split_seconds=2)
            log.seek(0)
            text = log.read().decode()
        self.assertEqual(code, 1)
        self.assertIn(TIME_EXCEEDED, text)

    @unittest.skipUnless(os.path.isdir('/proc/self'), 'needs Linux /proc')
    def test_compiler_dies_with_its_parent(self):
        import signal, sys, textwrap, time
        script = textwrap.dedent('''
            import os, sys, tempfile
            from tplmachine.compile_job import run_compiler
            with tempfile.TemporaryFile() as log:
                run_compiler([sys.executable, '-c', 'import os,time; print(os.getpid(), flush=True); time.sleep(60)'],
                             log=log, env=dict(os.environ), timeout=120, memory_limit=0, split_seconds=0)
        ''')
        parent = subprocess.Popen([sys.executable, '-c', script], env=dict(os.environ))
        time.sleep(3)
        kids = [int(p) for p in os.listdir('/proc') if p.isdigit()
                and open(f'/proc/{p}/stat').read().rsplit(')', 1)[1].split()[1] == str(parent.pid)]
        self.assertTrue(kids)
        parent.kill(); parent.wait()
        time.sleep(1)
        alive = [k for k in kids if os.path.exists(f'/proc/{k}') and open(f'/proc/{k}/stat').read().rsplit(')', 1)[1].split()[0] != 'Z']
        self.assertEqual(alive, [])

    def test_zero_budget_disables_the_watch(self):
        import sys
        from tplmachine.compile_job import run_compiler
        with tempfile.TemporaryFile() as log:
            self.assertEqual(run_compiler([sys.executable, '-c', 'pass'], log=log, env=dict(os.environ),
                                          timeout=60, memory_limit=0, split_seconds=0), 0)


class StrictMode(unittest.TestCase):
    def test_strict_export_disables_compile_budgets_only_while_it_runs(self):
        from tplmachine import execution_plan
        seen = {}

        def fake(model, inputs, output, **options):
            seen.update({k: os.environ.get(k) for k in ('FURYNO5_COMPILE_SPLIT_S', 'FURYNO5_COMPILE_MEM_BYTES')})
            return {'status': 'ok'}
        with patch.object(execution_plan, '_export_model_retrying', side_effect=fake), \
                patch.dict(os.environ, {'FURYNO5_COMPILE_SPLIT_S': '600'}):
            result = execution_plan.export_model(None, (), 'x.fxbx', strict=True)
            self.assertEqual(os.environ['FURYNO5_COMPILE_SPLIT_S'], '600')
        self.assertEqual(seen, {'FURYNO5_COMPILE_SPLIT_S': '0', 'FURYNO5_COMPILE_MEM_BYTES': '0'})
        self.assertTrue(result['strict'])



class CgroupMemoryExcludesReclaimableCache(unittest.TestCase):
    def test_inactive_file_pages_do_not_count_toward_the_guard(self):
        from tplmachine import compile_job
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'memory.current').write_text('1000\n')
            (root/'memory.max').write_text('2000\n')
            (root/'memory.stat').write_text('anon 100\nfile 900\ninactive_file 800\nactive_file 100\n')
            with patch('tplmachine.compile_job.Path', side_effect=lambda *a: root if a == ('/sys/fs/cgroup',) else Path(*a)):
                self.assertEqual(compile_job._cgroup_memory(), (200, 2000))
                (root/'memory.stat').unlink()
                self.assertEqual(compile_job._cgroup_memory(), (1000, 2000))
