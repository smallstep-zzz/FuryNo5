import json
import os
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

from tplmachine.inspector.experiments import snapshot


class BackgroundTests(unittest.TestCase):
    def test_stage_transition_keeps_native_target_separate_from_npu_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'experiments').mkdir();cpu=root/'cpu.json';compiler=root/'compiler.json'
            cpu.write_text(json.dumps(dict(phase='cpu_verified',configured_total_tokens=8192,
                validated_cpu_total_tokens=[37,8192],raw_tokens=[1]*1000)))
            registration=dict(schema='furyfast.experiment.v1',id='context',label='Context',scope='experimental',
                status_paths=[str(compiler),str(cpu)],packages=['/model.fxbx'])
            (root/'experiments/context-registration.json').write_text(json.dumps(registration))
            first=snapshot(root)['experiments'][0]
            self.assertEqual(first['input_profile'],dict(native_capacity=8192,cpu_validated=[37,8192]))
            compiler.write_text(json.dumps(dict(phase='compiling',configured_total_tokens=8192,
                service_target_total_tokens=8192,compiled_sequence_length=512,validated_npu_total_tokens=[],deadline_utc=None)))
            os.utime(cpu,ns=(1,1));row=snapshot(root)['experiments'][0]
            self.assertEqual(row['phase'],'compiling');self.assertIsNone(row['deadline_utc'])
            self.assertEqual(row['input_profile'],dict(native_capacity=8192,target=8192,compiled_length=512,npu_validated=[]))
            self.assertNotIn('raw_tokens',json.dumps(first))
            # An unreadable newer stage must not be hidden by an older success.
            compiler.write_text('x'*65537)
            self.assertEqual(snapshot(root)['experiments'],[])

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
