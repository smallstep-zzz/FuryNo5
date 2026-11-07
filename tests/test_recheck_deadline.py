import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tplmachine.io import write_json
from tplmachine.research.session_recheck import recheck


class RecheckDeadlineTests(unittest.TestCase):
    def test_no_deadline_runs_both_fresh_sessions(self):
        try:
            import fxbex.settings
        except ImportError:
            self.skipTest('optional FXBEX unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);accepted=[]
            for candidate in ('one','two'):
                original=root/'original'/candidate;original.mkdir(parents=True)
                for name in ('candidate.runnable','graph.json','source_graph.py','compiler_input_graph.py'):
                    (original/name).write_bytes(b'test-only')
                (original/'replay').mkdir();(original/'replay'/'entry').write_bytes(b'cache')
                write_json(original/'prepare.json',{'candidate_id':candidate,'output':str(original)})
                accepted.append({'query_id':'q','input_binding_sha256':'same','duration_ns':100,
                                 'candidate_id':candidate,'source_path':str(original/'source'),
                                 'expected_environment':{}})
            with patch('fxbex.settings.lock_path',return_value=root/'npu.lock'), \
                 patch('tplmachine.research.session_recheck.admit'), \
                 patch('tplmachine.research.session_recheck.device_batch',return_value={'records':[]}) as device, \
                 patch.dict('os.environ',{'TPL_BULK_DATA_ROOT':str(root/'bulk')}):
                recheck(root,'test',accepted,{'deadline_unix':None,'measurement_policy':{}},lambda:False)
                self.assertEqual(device.call_count,2)
                recheck(root,'expired',accepted,{'deadline_unix':0,'measurement_policy':{}},lambda:False)
                self.assertEqual(device.call_count,2)
