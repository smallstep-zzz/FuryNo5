import tempfile,unittest,importlib.util
from pathlib import Path
spec=importlib.util.spec_from_file_location('relocate',Path(__file__).resolve().parents[1]/'tools/relocate_research_data.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class RelocationTests(unittest.TestCase):
 def test_same_device_preserves_contents_inode_and_old_reference(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);source=root/'old';source.mkdir();file=source/'sample';file.write_bytes(b'fixture bytes');inode=file.stat().st_ino
   target=root/'new';r=m.move_tree(source,target)
   self.assertTrue(source.is_symlink());self.assertEqual((source/'sample').read_bytes(),b'fixture bytes');self.assertEqual((target/'sample').stat().st_ino,inode)
   self.assertEqual(m.move_tree(source,target)['status'],'already_linked')
 def test_destination_merge_is_refused(self):
  with tempfile.TemporaryDirectory() as d:
   source=Path(d)/'old';source.mkdir();target=Path(d)/'new';target.mkdir()
   with self.assertRaisesRegex(RuntimeError,'destination merge'):m.move_tree(source,target)
   self.assertFalse(source.is_symlink())
 def test_verified_copy_keeps_hardlinks_and_symlink_bytes(self):
  import os,sys
  if sys.platform!='linux':self.skipTest('GNU cp -a metadata behavior is checked on remote Linux')
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);source=root/'old';source.mkdir();(source/'a').write_bytes(b'payload');os.link(source/'a',source/'b');(source/'link').symlink_to('a')
   target=root/'new';m.move_tree(source,target,force_copy=True)
   self.assertEqual((target/'a').stat().st_ino,(target/'b').stat().st_ino);self.assertEqual((source/'link').read_bytes(),b'payload')
 def test_protected_directories_never_migrate(self):
  for p in ('/root/TPLMachine/reports','/root/TPLMachine/source_snapshots/v1','/data/source-v5/tensors','/data/predictors'):
   self.assertTrue(m.protected(p))
 def test_bulk_paths_preserve_campaign_and_report_location(self):
  import os
  from unittest.mock import patch
  from tplmachine.research.collection_cache import ModelCache
  from tplmachine.research.fixtures import store_tensor
  import torch
  with tempfile.TemporaryDirectory() as d:
   root=Path(d).resolve();campaign=root/'durable';campaign.mkdir();cache=root/'bulk'
   with patch.dict(os.environ,{'TPL_BULK_DATA_ROOT':str(cache)}):
    ref=store_tensor(torch.ones(8),campaign/'dataset');self.assertTrue(Path(ref['path']).is_relative_to(cache))
    owned=ModelCache(campaign);self.assertEqual(owned.root,campaign);self.assertTrue(owned.base.is_relative_to(cache));self.assertFalse((campaign/'model_cache').exists())
 def test_folder_copy_only_relocates_training_input(self):
  import sys
  if sys.platform!='linux':self.skipTest('GNU cp behavior checked on remote Linux')
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);source=root/'full_model';source.mkdir()
   for name in ('fixture.pt','model_state.pt','model.pt2','report.json','source.py'):(source/name).write_bytes(name.encode())
   m.move_fixture_folder(source,root/'cache')
   self.assertTrue((source/'fixture.pt').is_symlink());self.assertEqual([p.name for p in (root/'cache').iterdir()],['fixture.pt'])
   for name in ('model_state.pt','model.pt2','report.json','source.py'):self.assertFalse((source/name).is_symlink());self.assertEqual((source/name).read_bytes(),name.encode())
