import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tplmachine.research import pipeline


class PreparedQueueTests(unittest.TestCase):
    def exercise(self, stop_after_first=False):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            jobs = [{'candidate_id': str(i), 'output': str(root/'prepared'/str(i))}
                    for i in range(40)]
            finished = []
            running = [0, 0]
            lock = threading.Lock()
            consumed = []
            stopped = [False]

            def compile_job(job):
                with lock:
                    running[0] += 1
                    running[1] = max(running)
                time.sleep(.01)
                path = Path(job['output'])/'candidate.runnable'
                path.write_bytes(b'test')
                with lock:
                    running[0] -= 1
                    finished.append(job['candidate_id'])
                return dict(job, compile_pid=0, artifact_sha256=job['candidate_id'],
                            input_binding_sha256='input', features={'artifact_bytes': 4})

            def device(path, *args, **kwargs):
                self.assertEqual(len(finished), 40)
                self.assertEqual(running[0], 0)
                artifacts = json.loads(Path(path).read_text())['artifacts']
                self.assertEqual(len(artifacts), 1)
                consumed.append(artifacts[0]['candidate_id'])
                if stop_after_first:
                    stopped[0] = True
                return {'records': []}

            with patch.object(pipeline, 'scope', return_value={}), \
                 patch.object(pipeline, 'candidate_jobs', return_value=jobs), \
                 patch.object(pipeline, 'cpu_budget', return_value={
                     'compile_workers': 8, 'compile_threads': 3, 'torch_threads': 1}), \
                 patch.object(pipeline, 'memory_budget', return_value={
                     'available_bytes': 2**40, 'reserve_bytes': 0, 'per_compile_worker_bytes': 1}), \
                 patch.object(pipeline, 'compile_isolated', side_effect=compile_job), \
                 patch.object(pipeline, 'device_batch', side_effect=device), \
                 patch.object(pipeline.subprocess, 'check_output', return_value=''), \
                 patch('tplmachine.research.storage.admit', return_value={}), \
                 patch('fxbex.settings.lock_path', return_value=root/'device.lock'):
                pipeline.run_queries([{'query_id': 'test'}], root, {
                    'prepared_queue_jobs': 40, 'device_batch_jobs': 1,
                    'prepared_queue_bytes': 512*1024**2}, stop=lambda: stopped[0])
            self.assertLessEqual(running[1], 8)
            self.assertGreater(running[1], 1)
            result = json.loads((root/'pilot-result.json').read_text())
            self.assertEqual(result['remaining'], 39 if stop_after_first else 0)
            self.assertEqual(len(consumed), 1 if stop_after_first else 40)

    def test_forty_on_disk_one_at_a_time_on_device(self):
        self.exercise()

    def test_stop_retains_unconsumed_candidates_for_resume(self):
        self.exercise(stop_after_first=True)
