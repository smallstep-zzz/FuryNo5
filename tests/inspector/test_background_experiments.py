import json
from pathlib import Path
import tempfile
import unittest

from tplmachine.inspector.experiments import snapshot


class BackgroundTests(unittest.TestCase):
    def test_compact_filter_and_revision(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root/'experiments').mkdir()
            status = root/'status.json'
            status.write_text(json.dumps({'phase': 'compiling', 'warm_ms': [1]*1000,
                'variants': [{'units': 2, 'status': 'compiling', 'raw_trace': 'secret'}]}))
            registration = dict(schema='furyfast.experiment.v1', id='a', label='Model',
                scope='stage only', packages=['/a.fxbx'], status_path=str(status))
            (root/'experiments/a-registration.json').write_text(json.dumps(registration))
            result = snapshot(root, '/a.fxbx')
            self.assertEqual(result['experiments'][0]['phase'], 'compiling')
            self.assertNotIn('warm_ms', json.dumps(result))
            self.assertNotIn('raw_trace', json.dumps(result))
            self.assertEqual(snapshot(root, '/a.fxbx', result['rev']), {'rev': result['rev'], 'unchanged': True})
            self.assertEqual(snapshot(root, '/b.fxbx')['experiments'], [])
            status.write_text('x'*65537)
            self.assertEqual(snapshot(root)['experiments'], [])
            status.unlink(); target=root/'target'; target.write_text('{}'); status.symlink_to(target)
            self.assertEqual(snapshot(root)['experiments'], [])
