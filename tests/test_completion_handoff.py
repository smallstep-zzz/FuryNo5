import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.io import write_json
from tplmachine.research.completion_handoff import completion, tick, run


class CompletionHandoffTests(unittest.TestCase):
    def make(self, root):
        write_json(root/'collection_manifest.json', {'models': [
            {'repo': 'org/first', 'admission': 'allowed', 'split': 'train'},
            {'repo': 'org/second', 'admission': 'allowed', 'split': 'validation'}]})
        (root/'campaign.lock').touch()
        for repo in ('first', 'second'):
            write_json(root/'dataset/models'/('org--'+repo)/'complete.json', {
                'model': 'org/'+repo, 'status': 'processed', 'remaining_candidates': 0})

    def test_partial_failure_and_stop_are_never_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make(root)
            for status in ('safe_stop', 'stopped_by_request', 'deadline_reached'):
                write_json(root/'result.json', {'status': status})
                self.assertFalse(completion(root)['ready'])
            write_json(root/'result.json', {'status': 'queue_exhausted'})
            self.assertTrue(completion(root)['ready'])
            write_json(root/'dataset/models/org--second/complete.json', {
                'model': 'org/second', 'status': 'processed', 'remaining_candidates': 2})
            self.assertFalse(completion(root)['ready'])

    def test_dispatch_once_only_after_all_models_and_exit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'collection'; root.mkdir()
            output = Path(temp)/'next'
            self.make(root)
            command = ['python', '-m', 'next_stage']
            def launch(job, args):
                self.assertEqual(args, command)
                write_json(job/'request.json', {'command': args})
                return {'job': str(job), 'supervisor_pid': 123}
            with patch('tplmachine.research.completion_handoff.launch', side_effect=launch) as mocked:
                self.assertEqual(tick(root, output, command)['status'], 'waiting')
                write_json(root/'result.json', {'status': 'queue_exhausted'})
                self.assertEqual(tick(root, output, command)['status'], 'dispatched')
                self.assertEqual(tick(root, output, command)['status'], 'already_dispatched')
                self.assertEqual(mocked.call_count, 1)

    def test_server_timer_checks_every_five_minutes(self):
        with patch('tplmachine.research.completion_handoff.tick',side_effect=[
                {'status':'waiting'},{'status':'dispatched'}]), \
             patch('tplmachine.research.completion_handoff.time.sleep') as sleep:
            self.assertEqual(run('prior','next',['python'])['status'],'dispatched')
            sleep.assert_called_once_with(300)

    def test_final_receipt_does_not_start_while_collector_holds_lock(self):
        import fcntl
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);self.make(root)
            write_json(root/'result.json',{'status':'queue_exhausted'})
            with (root/'campaign.lock').open('a') as stream:
                fcntl.flock(stream,fcntl.LOCK_EX)
                self.assertEqual(completion(root)['reason'],'collector_still_running')
