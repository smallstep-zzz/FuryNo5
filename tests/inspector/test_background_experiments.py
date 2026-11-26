import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

from tplmachine.inspector.experiments import snapshot


class BackgroundTests(unittest.TestCase):
    def test_default_worker_preserves_virtualenv_python_symlink(self):
        from tplmachine.inspector.server import App
        from tplmachine.inspector.catalog import Catalog
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);python=root/'venv/bin/python';python.parent.mkdir(parents=True)
            python.symlink_to(sys.executable)
            app=App(Catalog([]),root/'data',python=str(python))
            self.assertEqual(app.python,str(python))

    def test_deployment_stamp_ignores_macos_tar_metadata(self):
        from tplmachine.inspector import source_stamp
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); (root/'server.py').write_text('code')
            with patch('tplmachine.inspector.__file__',str(root/'__init__.py')):
                original=source_stamp()
                (root/'._server.py').write_bytes(b'AppleDouble metadata')
                self.assertEqual(source_stamp(),original)
                (root/'server.py').write_text('changed')
                self.assertNotEqual(source_stamp(),original)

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
