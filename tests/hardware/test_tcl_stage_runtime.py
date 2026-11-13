"""Metadata/compiler-call tests; actual SDK/NPU gates are separate."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tcl_stages import partition_tcl,write_stages
from tcl_stage_runtime import available_memory,build_plan,compile_stage
from test_tcl_stages import fixture


class TclStageRuntime(unittest.TestCase):
    def test_effective_memory_uses_all_visible_ancestor_limits_without_cache_credit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);proc=root/'proc';cgroup=root/'cgroup'
            (proc/'self').mkdir(parents=True);(cgroup/'a/b').mkdir(parents=True)
            (proc/'meminfo').write_text('MemAvailable: 104857600 kB\n')
            (proc/'self/cgroup').write_text('0::/a/b\n')
            for relative,maximum,current in (('',80<<30,4<<30),('a',60<<30,45<<30),('a/b',50<<30,10<<30)):
                directory=cgroup/relative
                (directory/'memory.max').write_text(str(maximum))
                (directory/'memory.current').write_text(str(current))
                (directory/'memory.stat').write_text('inactive_file 999999999999\n')
            self.assertEqual(available_memory(proc_root=proc,cgroup_root=cgroup),15<<30)
            (cgroup/'a/memory.stat').write_text(f'inactive_file {8 << 30}\n')
            self.assertEqual(available_memory(proc_root=proc,cgroup_root=cgroup,reclaim_inactive_file=True),23<<30)

    def test_compile_bindings_and_plan_keep_typed_frontiers_resident(self):
        partition=partition_tcl(fixture(),max_tactics=4)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'stages';write_stages(partition,root)
            def compiler(source,base,**kwargs):
                return SimpleNamespace(contract=base|{'graph_metadata':source,'edf_path':'/tmp/fake.edf',
                    'edf_sha256':'a'*64,'expected_num_fusion':8,'abi':{'arity_verified':True},
                    'compatibility':{'sdk':'test'},'compiler_identity':{'version':'test'},'source_cache_reused':False})
            with patch('tplmachine.tcl_compiler.compile_source',side_effect=compiler) as mocked:
                for index in range(len(partition['stages'])):compile_stage(root,index)
            self.assertEqual(mocked.call_count,len(partition['stages']))
            plan=build_plan(root)
            self.assertEqual(plan['entries']['forward']['inputs'],['x','y'])
            self.assertEqual(plan['entries']['forward']['outputs'],['d','c'])
            self.assertEqual(plan['tensors']['c']['dtype'],'int32')
            self.assertEqual(plan['source_identity']['intermediates'],'device-resident dense values')
            available={'x','y'}
            for step in plan['entries']['forward']['steps']:
                self.assertTrue(set(step['inputs'])<=available);available.update(step['outputs'])
            self.assertEqual(set(plan['tensors']),available)

    def test_source_key_failure_is_retained_and_not_recompiled(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'stages';write_stages(partition_tcl(fixture(),max_tactics=4),root)
            with patch('tplmachine.tcl_compiler.compile_source',side_effect=ValueError('exact rejection')) as compiler:
                with self.assertRaisesRegex(ValueError,'exact rejection'):compile_stage(root,0)
                with self.assertRaisesRegex(RuntimeError,'retained source-key'):compile_stage(root,0)
                self.assertEqual(compiler.call_count,1)

    def test_changed_source_is_rejected_before_compiler_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'stages';manifest=write_stages(partition_tcl(fixture(),max_tactics=4),root)
            path=root/manifest['stages'][0]['source_path'];path.write_text(path.read_text().replace('%0 * %1','%0 + %1'))
            with patch('tplmachine.tcl_compiler.compile_source') as compiler:
                with self.assertRaisesRegex(ValueError,'source changed'):compile_stage(root,0)
                compiler.assert_not_called()


if __name__=='__main__':unittest.main()
