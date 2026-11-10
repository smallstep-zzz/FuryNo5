"""Do not wait for or signal an unrelated PID after a server restart."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.research import jobs


class JobIdentityTests(unittest.TestCase):
    def receipt(self,root,**changes):
        meta={'host':jobs.os.uname().nodename,'supervisor_pid':123,
              'proc_start':'42','boot_id':'original'}
        meta.update(changes)
        (root/'running.json').write_text(json.dumps(meta))
        (root/'request.json').write_text(json.dumps({'command':['test-only']}))

    def test_restart_is_interruption_without_a_compiler_verdict_or_pid_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.receipt(root)
            with patch.object(jobs,'_boot_id',return_value='new'), \
                    patch.object(jobs,'pidfd_open',side_effect=AssertionError('unrelated PID')):
                result=jobs.wait(root)
            self.assertEqual(result['status'],'infrastructure_interrupted')
            self.assertEqual(result['compiler_verdict'],'unknown')
            self.assertFalse((root/'result.json').exists())

    def test_reused_and_missing_process_are_not_running(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.receipt(root)
            for outcome in (('different','S'),FileNotFoundError()):
                with patch.object(jobs,'_boot_id',return_value='original'), \
                        patch.object(jobs,'_process_identity',side_effect=outcome if isinstance(outcome,Exception) else None,
                                     return_value=outcome):
                    self.assertEqual(jobs.status(root)['status'],'infrastructure_interrupted')

    def test_old_receipt_starttime_is_checked_and_completion_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);self.receipt(root,boot_id=None)
            with patch.object(jobs,'_process_identity',return_value=('42','S')):
                self.assertEqual(jobs.status(root)['status'],'running')
            (root/'result.json').write_text(json.dumps({'status':'completed','returncode':0}))
            with patch.object(jobs,'_process_identity',side_effect=AssertionError('finished')):
                self.assertEqual(jobs.status(root)['status'],'completed')


if __name__=='__main__':unittest.main()
