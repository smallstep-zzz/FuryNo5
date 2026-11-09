import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from run_repair_cohort import memory_headroom,preparation_budget

class Coordinator(unittest.TestCase):
 def test_large_compiler_peak_overrides_small_weight_estimate(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'result.json').write_text(json.dumps({'model':'large-planner','peak_rss_kib':48*1024**2}))
   self.assertEqual(preparation_budget(['large-planner','small'],p),80*1024**3)
 def test_clean_cache_is_not_counted_as_unreclaimable_memory(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'memory.max').write_text('100');(p/'memory.current').write_text('90');(p/'memory.stat').write_text('file 70\nfile_dirty 5\nfile_writeback 4\nshmem 6\nunevictable 2\ninactive_file 1\n')
   self.assertEqual(memory_headroom(p),63)
 def test_latest_failure_is_visible_and_feature_receipts_do_not_crash_report(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);runs=p/'runs';runs.mkdir()
   for name,value,mtime in [('old',{'model':'org/model','compute_dtype':'float32','status':'passed'},1),('new',{'model':'org/model','compute_dtype':'float32','status':'failed','error':'compile error'},2),('feature',{'case':'log1p','status':'passed'},3)]:
    folder=runs/name;folder.mkdir();f=folder/'result.json';f.write_text(json.dumps(value));os.utime(f,(mtime,mtime))
   subprocess.run([sys.executable,str(Path(__file__).with_name('report.py')),'--root',str(p)],check=True,stdout=subprocess.DEVNULL)
   latest=json.loads((p/'latest-summary.json').read_text());self.assertEqual(len(latest),1);self.assertEqual(latest[0]['status'],'failed');self.assertIn('failed',(p/'SUMMARY.md').read_text())
