from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from tplmachine.compiler_identity import compiler_version_text, _cache


class CompilerIdentityTests(unittest.TestCase):
    def setUp(self):
        _cache.clear()
        tmp = tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exe = self.root/'furiosa-tcc';self.exe.write_text('compiler1')
        self.sdk = {'furiosa-tcc': 'v1'}

    def test_repeated_query_and_concurrent_queries_run_once(self):
        def answer(*args, **kwargs):
            time.sleep(.01)
            return 'version1\n'
        run = Mock(side_effect=answer)
        with patch('shutil.which', return_value=str(self.exe)), patch('subprocess.check_output',run):
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(lambda _: compiler_version_text(self.sdk),range(16)))
        self.assertEqual(results,['version1']*16)
        self.assertEqual(run.call_count,1)

    def test_executable_replace_sdk_and_environment_changes_invalidate(self):
        run = Mock(return_value='v1')
        with patch('shutil.which', return_value=str(self.exe)), patch('subprocess.check_output',run):
            compiler_version_text(self.sdk)
            old = self.exe.stat()
            new = self.root/'new';new.write_text('compiler2')
            os.utime(new,ns=(old.st_atime_ns,old.st_mtime_ns));new.replace(self.exe)
            compiler_version_text(self.sdk)
            compiler_version_text({'furiosa-tcc':'v2'})
            with patch.dict(os.environ,{'LD_LIBRARY_PATH':'different-sdk-library'}):
                compiler_version_text({'furiosa-tcc':'v2'})
        self.assertEqual(run.call_count,4)

    def test_path_selection_and_in_place_write_invalidate(self):
        other=self.root/'other';other.write_text('compiler1')
        run=Mock(return_value='v1')
        with patch('shutil.which',return_value=str(self.exe)) as which,patch('subprocess.check_output',run):
            compiler_version_text(self.sdk)
            self.exe.write_text('updated-compiler-longer')
            compiler_version_text(self.sdk)
            which.return_value=str(other)
            compiler_version_text(self.sdk)
        self.assertEqual(run.call_count,3)

    def test_missing_executable_and_failed_query_are_not_cached(self):
        run=Mock(return_value='v1')
        with patch('shutil.which',return_value=None),patch('subprocess.check_output',run):
            compiler_version_text(self.sdk);compiler_version_text(self.sdk)
        self.assertEqual(run.call_count,2)
        run=Mock(side_effect=[OSError('unavailable'),'v2'])
        with patch('shutil.which',return_value=str(self.exe)),patch('subprocess.check_output',run):
            with self.assertRaises(OSError):compiler_version_text(self.sdk)
            self.assertEqual(compiler_version_text(self.sdk),'v2')

    def test_mid_query_replacement_fails_closed(self):
        def changing(*args,**kwargs):
            self.exe.write_text('changed while querying')
            return 'obsolete'
        with patch('shutil.which',return_value=str(self.exe)),patch('subprocess.check_output',side_effect=changing):
            with self.assertRaises(RuntimeError):compiler_version_text(self.sdk)
        self.assertEqual(_cache,{})


if __name__=='__main__':
    unittest.main()
