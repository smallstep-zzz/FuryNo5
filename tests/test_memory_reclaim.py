import tempfile
import unittest
from pathlib import Path
from tplmachine.research.watchdog import memory_budget

G=1024**3

class MemoryReclaimTests(unittest.TestCase):
    def budget(self,*,inactive=60*G,dirty=0,mapped=0,pressure=0,host=100*G,stat=True):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'meminfo').write_text(f'MemTotal: {160*G//1024} kB\nMemAvailable: {host//1024} kB\n')
            (root/'memory.max').write_text(str(80*G))
            (root/'memory.current').write_text(str(72*G))
            if stat:(root/'memory.stat').write_text(f'anon {10*G}\ninactive_file {inactive}\nfile_dirty {dirty}\nfile_writeback 0\nshmem 0\nfile_mapped {mapped}\n')
            (root/'memory.pressure').write_text(f'some avg10={pressure} avg60=0.00 avg300=0.00 total=0\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=0\n')
            return memory_budget(proc_root=root,cgroup_root=root)

    def test_cold_cache_credit_retains_reserve(self):
        b=self.budget()
        self.assertEqual(b['available_without_reclaim_bytes'],8*G)
        self.assertEqual(b['reclaim_credit_bytes'],30*G)
        self.assertEqual(b['available_bytes'],38*G)
        self.assertEqual(b['reserve_bytes'],8*G)

    def test_dirty_mapped_host_limit_and_pressure(self):
        self.assertEqual(self.budget(dirty=10*G,mapped=10*G)['reclaim_credit_bytes'],20*G)
        self.assertEqual(self.budget(host=12*G)['available_bytes'],12*G)
        self.assertEqual(self.budget(pressure=2)['available_bytes'],8*G)

    def test_no_cache_or_missing_statistics_does_not_invent_memory(self):
        self.assertEqual(self.budget(inactive=0)['available_bytes'],8*G)
        self.assertEqual(self.budget(stat=False)['available_bytes'],8*G)
