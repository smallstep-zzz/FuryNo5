import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from tplmachine.io import write_json,digest
from tplmachine.research.collection_cache import ModelCache,cleanup_finished_caches


class CacheWatermarkTests(unittest.TestCase):
    def test_below_ninety_never_runs_hf_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=ModelCache(tmp);done=Path(tmp)/'complete.json'
            write_json(done,{'status':'processed','remaining_candidates':0})
            with patch('tplmachine.research.collection_cache.shutil.disk_usage',return_value=SimpleNamespace(total=100,used=89,free=11)), \
                 patch.object(c,'_cleanup') as remove:
                self.assertFalse(c.cleanup_completed(done))
                remove.assert_not_called()

    def test_high_water_only_completed_idle_slots_and_stops_below_ninety(self):
        with tempfile.TemporaryDirectory() as tmp,patch.dict('os.environ',{'TPL_BULK_DATA_ROOT':str(Path(tmp)/'bulk')}):
            root=Path(tmp)/'campaign';items=[{'repo':'unit/'+x,'revision':'r'} for x in ('active','finished','unused')]
            caches=[]
            for item in items:
                c=ModelCache(root/'download_slots'/digest(item)[:24]);caches.append(c)
                folder=c.hub/('models--'+item['repo'].replace('/','--'));folder.mkdir();(folder/'weights').write_bytes(b'test')
                if item['repo']!='unit/unused':
                    write_json(root/'dataset/models'/item['repo'].replace('/','--')/'complete.json',{'status':'processed','remaining_candidates':0})
            used=[95]
            def disk(*args):return SimpleNamespace(total=100,used=used[0],free=100-used[0])
            def remove(cache,reason):
                for folder in cache.hub.glob('models--*'):shutil.rmtree(folder)
                used[0]=89
            with caches[0].lock(), \
                 patch('tplmachine.research.collection_cache.shutil.disk_usage',side_effect=disk), \
                 patch.object(ModelCache,'_cleanup',remove):
                result=cleanup_finished_caches(root,items)
            self.assertEqual(result['deleted_models'],['unit/finished'])
            self.assertEqual(result['active_slots_preserved'],['unit/active'])
            self.assertTrue((caches[0].hub/'models--unit--active/weights').exists())
            self.assertTrue((caches[2].hub/'models--unit--unused/weights').exists())
