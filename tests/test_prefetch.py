import concurrent.futures
import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.research.prefetch import DownloadQueue
from tplmachine.research.collection_cache import ModelCache
from tplmachine.research.storage import split_budgets, enforce_limits
from tplmachine.io import InputError, read_json


class PrefetchTests(unittest.TestCase):
    def test_three_downloaders_and_model_local_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = [dict(repo='org/m'+str(i), revision=str(i), admission='allowed',
                          split='train', expected_download_bytes=10) for i in range(24)]
            running = [0, 0]
            lock = threading.Lock()

            def download(queue, request):
                with lock:
                    running[0] += 1
                    running[1] = max(running)
                try:
                    task = read_json(request)
                    cache = ModelCache(task['slot'])
                    folder = cache.hub/('models--'+task['item']['repo'].replace('/', '--'))
                    folder.mkdir()
                    (cache.hub/'blobs').mkdir(exist_ok=True)
                    (cache.hub/'blobs'/'shared').write_bytes(b'checkpoint')
                    (folder/'blobs').mkdir()
                    (folder/'blobs'/'alias').symlink_to('../../blobs/shared')
                    (folder/'snapshots').mkdir()
                    (folder/'snapshots'/'weights').symlink_to('../blobs/alias')
                    time.sleep(.03)
                    return {'returncode': 0}
                finally:
                    with lock:
                        running[0] -= 1

            def cleanup(cache, reason):
                for folder in cache.hub.glob('models--*'):
                    shutil.rmtree(folder)

            with patch.dict('os.environ', {'TPL_BULK_DATA_ROOT': str(root/'bulk')}), \
                 patch('tplmachine.research.prefetch.admit'), \
                 patch.object(ModelCache, 'cleanup', cleanup), \
                 patch.object(DownloadQueue, 'download', download):
                with DownloadQueue(root/'campaign', items, None, lambda: False) as queue:
                    queue.wait_for_downloads()
                    self.assertEqual(running, [0, 3])
                    self.assertEqual(len(queue.pending), 20)
                    queue.activate(items[0])
                    target=queue.cache_for(items[0])
                    weight=target.hub/'models--org--m0'/'snapshots'/'weights'
                    self.assertEqual(weight.read_bytes(),b'checkpoint')
                    self.assertFalse(target.cleanup_completed(root/'not-complete.json'))
                    self.assertTrue(weight.is_file())
                    (root/'complete.json').write_text(json.dumps({'status':'processed','remaining_candidates':0}))
                    self.assertTrue(target.cleanup_completed(root/'complete.json'))
                    queue.consumed(items[0])
                    second = ModelCache(queue.pending['org/m1'][1])
                    self.assertEqual((second.hub/'models--org--m1'/'snapshots'/'weights').read_bytes(),b'checkpoint')
                    queue.consumed(items[1])
                    self.assertTrue((second.hub/'models--org--m1'/'snapshots'/'weights').is_file())

    def test_separate_project_and_cache_limits(self):
        with patch.dict('os.environ', {
            'TPL_CACHE_ROOT': '/tmp/cache', 'TPL_BULK_DATA_ROOT': '/tmp/cache/data',
            'TPL_DATA_LIMIT_BYTES': '1000000000000',
            'TPL_PROJECT_DATA_LIMIT_BYTES': '100000000000'}):
            report = {'budgets': split_budgets([
                ('/tmp/cache/data', 200_000_000_000), ('/tmp/project/data', 50_000_000_000)])}
            enforce_limits(report, '/tmp/project', 1_000_000)
            report['budgets']['project']['used_bytes'] = 101_000_000_000
            with self.assertRaises(InputError):
                enforce_limits(report, '/tmp/project', 0)
