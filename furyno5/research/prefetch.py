"""Three bounded HF download subprocesses; promotion only after the reader exited."""
import concurrent.futures as cf
import json, os, sys, time
from pathlib import Path
from ..io import digest, read_json, write_json, InputError
from .collection_cache import ModelCache, append
from .storage import admit
from .watchdog import observe


class DownloadQueue:
    def __init__(self, root, items, deadline, stop, lookahead=20, include_final_test=False):
        self.root = Path(root)
        self.deadline, self.stop = deadline, stop
        self.lookahead = lookahead
        self.items = iter(item for item in items if item.get('admission') == 'allowed'
                          and (include_final_test or item.get('split') != 'final_test')
                          and not (self.root/'dataset/models'/item['repo'].replace('/', '--')/'complete.json').exists()
                          and not ((self.root/'dataset/models'/item['repo'].replace('/', '--')/'extraction.json').exists()
                                   and (self.root/'dataset/models'/item['repo'].replace('/', '--')/'fixtures.json').exists()))
        self.pool = cf.ThreadPoolExecutor(max_workers=3)
        self.pending = {}

    def fill(self):
        while len(self.pending) < self.lookahead and not self.stop() and (self.deadline is None or time.time() < self.deadline-180):
            item = next(self.items, None)
            if item is None:
                break
            reserved = sum(v[0]['expected_download_bytes'] for v in self.pending.values())
            admit(self.root, 2*(reserved+item['expected_download_bytes'])+512*1024**2)
            key = digest({'repo': item['repo'], 'revision': item['revision']})[:24]
            slot = self.root/'download_slots'/key
            request = slot/'request.json'
            write_json(request, {'item': item, 'slot': str(slot)})
            self.pending[item['repo']] = (item, slot, self.pool.submit(self.download, request))

    def download(self, request):
        task = read_json(request)
        cache = ModelCache(task['slot'])
        env = dict(os.environ, **cache.environment(), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        receipt = observe([sys.executable, '-m', __name__, str(request)],
                          request.parent/'download.log', env=env,
                          timeout=900 if self.deadline is None else max(1, min(900, self.deadline-time.time()-90)))
        append(self.root/'reports/downloads.jsonl', {
            'model': task['item']['repo'], 'slot': task['slot'], **receipt})
        return receipt

    def cache_for(self, item):
        key = digest({'repo': item['repo'], 'revision': item['revision']})[:24]
        return ModelCache(self.root/'download_slots'/key)

    def activate(self, item):
        entry = self.pending.get(item['repo'])
        if entry is None:
            return None
        # Keep the entire HF cache root intact: modern HF blobs may be shared
        # outside models--repo, so moving that subdirectory breaks its links.
        return entry[2].result()

    def wait_for_downloads(self):
        # No network/download CPU activity during exclusive NPU timing windows.
        for _, _, future in self.pending.values():
            future.result()

    def consumed(self, item):
        entry = self.pending.pop(item['repo'], None)
        if entry is not None:
            entry[2].result()
        # Completion cleanup belongs to the model consumer, never this queue.
        self.fill()

    def __enter__(self):
        try:
            self.fill()
        except BaseException:
            self.pool.shutdown(wait=True, cancel_futures=True)
            raise
        return self

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True, cancel_futures=True)


def main(request):
    from huggingface_hub import HfApi, snapshot_download
    task = read_json(request)
    item, cache = task['item'], ModelCache(task['slot'])
    with cache.lock():
        # Limit to top-level files actually used by the existing model loader.
        files = HfApi().list_repo_files(item['repo'], revision=item['revision'])
        suffix = '.safetensors' if item['safetensors'] else '.bin'
        selected = item.get('download_files') or [f for f in files if '/' not in f and
                    (f.endswith('.json') or f.endswith(suffix))]
        if any(f not in files or f.startswith('/') or '..' in Path(f).parts for f in selected):
            raise InputError('unverified download file selection')
        if not any(f.endswith(suffix) for f in selected):
            raise InputError('no pinned checkpoint files selected')
        path = snapshot_download(item['repo'], revision=item['revision'],
                                 cache_dir=str(cache.hub), allow_patterns=selected,
                                 max_workers=2)
        write_json(Path(task['slot'])/'ready.json', {
            'model': item['repo'], 'revision': item['revision'],
            'files': selected, 'snapshot': path, 'time': time.time()})


if __name__ == '__main__':
    main(sys.argv[1])
