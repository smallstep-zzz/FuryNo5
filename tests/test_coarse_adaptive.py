"""Adaptive control/semantic proofs. Mock compilers are never NPU evidence."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from furyno5.coarse_adaptive import semantic_bisection, replace_failed, failed_region, run_adaptive


def blocks(sizes):
    rows = []
    for i,size in enumerate(sizes):
        rows += [dict(name=f'b{i}_{j}', modules=['', 'net', f'net.block{i}']) for j in range(size)]
    return rows


class SemanticBisection(unittest.TestCase):
    def test_unequal_complete_blocks_are_not_cut_at_an_equal_node_count(self):
        nodes = blocks([3, 5, 4])
        names = [row['name'] for row in nodes]
        children, reason = semantic_bisection(nodes, names)
        self.assertEqual(list(map(len,children)),[8,4])
        self.assertEqual(reason['kind'],'complete_module_boundary')
        self.assertEqual(children[0]+children[1],names)

    def test_interleaved_branch_module_is_not_cut(self):
        nodes = blocks([2, 2, 4])
        nodes[4]['modules'] = nodes[0]['modules']
        children, _ = semantic_bisection(nodes, [n['name'] for n in nodes])
        self.assertEqual(list(map(len,children)),[5,3])
        # Every complete module interval must lie entirely on one side.
        left = set(children[0])
        for module in {row['modules'][-1] for row in nodes}:
            memberships = {row['name'] in left for row in nodes if row['modules'][-1] == module}
            self.assertEqual(len(memberships),1)

    def test_no_metadata_or_atomic_leaf_does_not_fall_back_to_per_op(self):
        for nodes in ([dict(name=str(i),modules=[]) for i in range(8)], blocks([3])):
            with self.subTest(nodes=nodes),self.assertRaises(ValueError):
                semantic_bisection(nodes,[n['name'] for n in nodes])

    def test_only_failed_leaf_changes_and_source_coverage_is_exact(self):
        regions=[['a','b'],['c','d','e','f'],['g','h']]
        result=replace_failed(regions,regions[1],[['c','d'],['e','f']])
        self.assertEqual(result,[regions[0],['c','d'],['e','f'],regions[2]])
        self.assertIs(result[0],regions[0]);self.assertIs(result[-1],regions[-1])
        with self.assertRaises(ValueError):replace_failed(regions,regions[1],[['c','d'],['d','f']])

    def test_guard_during_preparation_is_not_a_compile_rejection(self):
        manifest={'source_regions':{'unit0':['a','b']}}
        for phase in ['preflight','prepare:unit0','reuse:unit0']:
            with self.subTest(phase=phase),self.assertRaises(ValueError):
                failed_region({'status':phase},manifest,memory_guard=True)
        self.assertEqual(failed_region({'status':'compile:unit0'},manifest,memory_guard=True),['a','b'])
        with self.assertRaises(ValueError):
            failed_region({'status':'compile:unit0_failed','error_type':'ValueError'},manifest)


class AdaptiveControl(unittest.TestCase):
    def test_default_search_has_no_four_or_ten_partition_cap(self):
        nodes=blocks([2]*6);names=[n['name'] for n in nodes];counts=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);capture=root/'capture';capture.mkdir();(capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256':hashlib.sha256(b'graph').hexdigest()}))
            def compile_until_small(argv,**kwargs):
                out=Path(argv[argv.index('--output')+1]);out.mkdir()
                count=int(argv[argv.index('--parts')+1]);counts.append(count)
                regions=[names] if count==1 else json.loads(Path(argv[argv.index('--regions')+1]).read_text())
                mapping={f'u{i}':r for i,r in enumerate(regions)};bad=next((k for k,r in mapping.items() if len(r)>2),None)
                units={k:{'status':'compiler_rejected' if k==bad else 'compiled_not_executed'} for k in mapping}
                (out/'result.json').write_text(json.dumps({'status':'partial_compilation_failed' if bad else 'compiled_not_executed','units':units}))
                (out/('stage.partial.json' if bad else 'stage.json')).write_text(json.dumps({'source_regions':mapping}))
                return int(bad is not None)
            self.assertEqual(run_adaptive(capture,root/'out',['builder'],nodes=nodes,runner=compile_until_small),0)
            self.assertEqual(counts,[1,2,3,4,5,6])

    def test_budget_stop_is_pending_and_does_not_reset_the_journal(self):
        nodes=blocks([4,4]);names=[n['name'] for n in nodes]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);capture=root/'capture';capture.mkdir();(capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256':hashlib.sha256(b'graph').hexdigest()}))
            def reject(argv,**kwargs):
                out=Path(argv[argv.index('--output')+1]);out.mkdir()
                (out/'result.json').write_text(json.dumps({'status':'compile:unit0_failed','error_type':'UnsupportedOpError'}))
                (out/'stage.partial.json').write_text(json.dumps({'source_regions':{'unit0':names}}))
                return 1
            output=root/'out'
            self.assertEqual(run_adaptive(capture,output,['builder'],nodes=nodes,runner=reject,split_budget=0),1)
            result=json.loads((output/'result.json').read_text());self.assertEqual(result['status'],'repair_budget_exhausted')
            history=json.loads((output/'history.json').read_text())
            self.assertEqual(len(history['attempts']),1);self.assertFalse(history['whole_model_optimization_complete'])

    def test_memory_guard_retries_fewer_threads_before_splitting(self):
        nodes=blocks([4,4]);names=[n['name'] for n in nodes];calls=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);capture=root/'capture';capture.mkdir();(capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256':hashlib.sha256(b'graph').hexdigest()}))
            def compiler(argv,log,env,**kwargs):
                threads=env['RAYON_NUM_THREADS'];calls.append((int(argv[argv.index('--parts')+1]),threads))
                out=Path(argv[argv.index('--output')+1]);out.mkdir()
                if threads=='2':
                    (out/'result.json').write_text(json.dumps({'status':'compiled_not_executed','units':{'u0':{'status':'compiled_not_executed'}}}))
                    (out/'stage.json').write_text(json.dumps({'source_regions':{'u0':names}}));return 0
                from furyno5.compile_job import MEMORY_EXCEEDED;log.write(MEMORY_EXCEEDED.encode()+b'\n');log.flush()
                (out/'result.json').write_text(json.dumps({'status':'compile:u0','units':{'u0':{'status':'compiling'}}}))
                (out/'stage.partial.json').write_text(json.dumps({'source_regions':{'u0':names}}));return 1
            output=root/'out'
            self.assertEqual(run_adaptive(capture,output,['builder'],nodes=nodes,runner=compiler,thread_schedule=(8,4,2),split_budget=0),0)
            self.assertEqual(calls,[(1,'8'),(1,'4'),(1,'2')])
            history=json.loads((output/'history.json').read_text())
            self.assertEqual([a['threads'] for a in history['attempts']],['8','4','2'])

    def test_unit_per_process_continues_in_new_processes_without_reset(self):
        nodes=blocks([4,4,4]);names=[n['name'] for n in nodes];calls=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);capture=root/'capture';capture.mkdir();(capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256':hashlib.sha256(b'graph').hexdigest()}))
            split=[names[:4],names[4:8],names[8:]];mapping={f'u{i}':r for i,r in enumerate(split)}
            def compiler(argv,log,env,**kwargs):
                self.assertEqual(argv[argv.index('--stop-after-fresh')+1],'1')
                calls.append(('--reuse' in argv,env['RAYON_NUM_THREADS']))
                out=Path(argv[argv.index('--output')+1]);out.mkdir();done=len(calls)
                units={f'u{i}':{'status':'compiled_not_executed'} for i in range(done)}
                if done<3:
                    (out/'result.json').write_text(json.dumps({'status':'paused_after_fresh_units','units':units}))
                    (out/'stage.partial.json').write_text(json.dumps({'source_regions':mapping}));return 3
                (out/'result.json').write_text(json.dumps({'status':'compiled_not_executed','units':units}))
                (out/'stage.json').write_text(json.dumps({'source_regions':mapping}));return 0
            output=root/'out'
            self.assertEqual(run_adaptive(capture,output,['builder'],nodes=nodes,runner=compiler,thread_schedule=(12,8),
                                          split_budget=0,initial_regions=split,unit_per_process=True),0)
            self.assertEqual(calls,[(False,'12'),(True,'12'),(True,'12')])

    def test_unit_per_process_count_is_passed_and_checked(self):
        nodes=blocks([4,4]);names=[n['name'] for n in nodes];seen=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);capture=root/'capture';capture.mkdir();(capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256':hashlib.sha256(b'graph').hexdigest()}))
            split=[names[:4],names[4:]]
            def compiler(argv,log,env,**kwargs):
                seen.append(argv[argv.index('--stop-after-fresh')+1])
                out=Path(argv[argv.index('--output')+1]);out.mkdir()
                (out/'result.json').write_text(json.dumps({'status':'compiled_not_executed','units':{'u0':{'status':'compiled_not_executed'},'u1':{'status':'compiled_not_executed'}}}))
                (out/'stage.json').write_text(json.dumps({'source_regions':{'u0':split[0],'u1':split[1]}}));return 0
            self.assertEqual(run_adaptive(capture,root/'out',['builder'],nodes=nodes,runner=compiler,split_budget=0,
                                          initial_regions=split,unit_per_process=8),0)
            self.assertEqual(seen,['8'])
            with self.assertRaises(ValueError):
                run_adaptive(capture,root/'bad',['builder'],nodes=nodes,runner=compiler,unit_per_process=0)

    def test_initial_regions_start_from_an_earlier_partition(self):
        nodes=blocks([4,4]);names=[n['name'] for n in nodes];seen=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);capture=root/'capture';capture.mkdir();(capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256':hashlib.sha256(b'graph').hexdigest()}))
            def compiler(argv,**kwargs):
                regions=json.loads(Path(argv[argv.index('--regions')+1]).read_text());seen.append(regions)
                out=Path(argv[argv.index('--output')+1]);out.mkdir();mapping={f'u{i}':r for i,r in enumerate(regions)}
                (out/'result.json').write_text(json.dumps({'status':'compiled_not_executed','units':{k:{'status':'compiled_not_executed'} for k in mapping}}))
                (out/'stage.json').write_text(json.dumps({'source_regions':mapping}));return 0
            split=[names[:4],names[4:]]
            self.assertEqual(run_adaptive(capture,root/'out',['builder'],nodes=nodes,runner=compiler,initial_regions=split),0)
            self.assertEqual(seen,[split])
            with self.assertRaises(ValueError):
                run_adaptive(capture,root/'bad',['builder'],nodes=nodes,runner=compiler,initial_regions=[names[4:],names[:4]])

    def test_one_two_three_reuses_successful_prefix_and_ends_compiled_only(self):
        nodes=blocks([4,4,4]);names=[n['name'] for n in nodes];calls=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);capture=root/'capture';capture.mkdir();(capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256':hashlib.sha256(b'graph').hexdigest()}))
            def compiler(argv,**kwargs):
                calls.append((argv,kwargs));out=Path(argv[argv.index('--output')+1]);out.mkdir()
                count=int(argv[argv.index('--parts')+1]);regions=[names] if count==1 else json.loads(Path(argv[argv.index('--regions')+1]).read_text())
                mapping={f'u{i}':r for i,r in enumerate(regions)}
                units={name:{'status':'compiled_not_executed'} for name in mapping}
                if count<3:units['u'+str(count-1)]={'status':'compiler_rejected'}
                (out/'result.json').write_text(json.dumps({'status':'compiled_not_executed' if count==3 else 'partial_compilation_failed','units':units}))
                (out/('stage.json' if count==3 else 'stage.partial.json')).write_text(json.dumps({'source_regions':mapping,'units':{k:v for k,v in units.items() if v['status']=='compiled_not_executed'}}))
                return 0 if count==3 else 1
            output=root/'out'
            self.assertEqual(run_adaptive(capture,output,['builder'],nodes=nodes,runner=compiler),0)
            self.assertEqual([int(a[a.index('--parts')+1]) for a,_ in calls],[1,2,3])
            self.assertNotIn('--reuse',calls[0][0]);self.assertIn('--reuse',calls[2][0])
            second=json.loads(Path(calls[1][0][calls[1][0].index('--regions')+1]).read_text())
            third=json.loads(Path(calls[2][0][calls[2][0].index('--regions')+1]).read_text())
            self.assertEqual(second[0],third[0])
            result=json.loads((output/'result.json').read_text())
            self.assertEqual(result['region_count'],3);self.assertFalse(result['optimization_complete'])
            self.assertEqual(result['npu_execution'],'not_run')
            self.assertEqual(calls[0][1]['cgroup_memory_limit'],77_000_000_000)
            self.assertIsNone(calls[0][1]['timeout']);self.assertEqual(calls[0][1]['split_seconds'],0)
            with self.assertRaises(FileExistsError):run_adaptive(capture,output,['builder'],nodes=nodes,runner=compiler)

    def test_keep_going_splits_rejected_regions_and_reports_the_unrepairable_one(self):
        # Attempt 1 whole -> rejected, split in two. Attempt 2: block0 is one atomic module, so it cannot be split
        # (unrepaired) while block1 compiles. The run must stop as partial_repair_required, not at the first failure.
        nodes=blocks([4,4]);names=[n['name'] for n in nodes];attempts=[]
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);capture=root/'capture';capture.mkdir();(capture/'stage.pt2').write_bytes(b'graph')
            (capture/'contract.json').write_text(json.dumps({'stage.pt2_sha256':hashlib.sha256(b'graph').hexdigest()}))
            def compiler(argv,**kwargs):
                out=Path(argv[argv.index('--output')+1]);out.mkdir()
                count=int(argv[argv.index('--parts')+1])
                regions=[names] if count==1 else json.loads(Path(argv[argv.index('--regions')+1]).read_text())
                attempts.append(count)
                mapping={f'u{i}':r for i,r in enumerate(regions)}
                rejected={'u0'} if count==1 or count==2 else set()
                units={n:({'status':'compiler_rejected'} if n in rejected else {'status':'compiled_not_executed'}) for n in mapping}
                (out/'result.json').write_text(json.dumps({'status':'partial_compilation_failed','units':units}))
                (out/'stage.partial.json').write_text(json.dumps({'source_regions':mapping,'units':{}}))
                return 1
            output=root/'out'
            self.assertEqual(run_adaptive(capture,output,['builder'],nodes=nodes,runner=compiler),1)
            self.assertEqual(attempts,[1,2])
            result=json.loads((output/'result.json').read_text())
            self.assertEqual(result['status'],'partial_repair_required')
            self.assertEqual(len(result['unrepaired']),1)
            self.assertFalse(result['optimization_complete'])
            self.assertEqual(result['npu_execution'],'not_run')

    def test_cli_omitted_parts_starts_adaptive_instead_of_fixed_four(self):
        path=Path(__file__).parent/'hardware/build_coarse_bundle.py'
        spec=importlib.util.spec_from_file_location('adaptive_builder_cli',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with patch('furyno5.coarse_adaptive.run_adaptive',return_value=7) as run:
            self.assertEqual(module.main(['--captured','capture','--output','out','--materialize-state']),7)
        args=run.call_args
        self.assertNotIn('--parts',args.args[2]);self.assertIn('--materialize-state',args.args[2])


@unittest.skipUnless(os.environ.get('FURY_TEST_TORCH')=='1','explicit Torch oracle opt-in')
class ActualCpuBoundaries(unittest.TestCase):
    def test_selected_module_boundary_preserves_frozen_values_on_changed_input(self):
        import torch
        from furyno5.coarse_partition import partition_exported
        class Block(torch.nn.Module):
            def __init__(self):super().__init__();self.linear=torch.nn.Linear(4,4)
            def forward(self,x):return self.linear(x).relu()+x
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.layers=torch.nn.ModuleList([Block() for _ in range(3)])
            def forward(self,x):
                for layer in self.layers:x=layer(x)
                return x,x.square()
        model=Model().eval().requires_grad_(False);x=torch.arange(12,dtype=torch.float32).reshape(3,4)
        ep=torch.export.export(model,(x,),strict=False)
        nodes=[{'name':n.name,'modules':[v[0] for v in n.meta.get('nn_module_stack',{}).values()]}
               for n in ep.module().graph.nodes if n.op in ('call_function','call_method')]
        children,_=semantic_bisection(nodes,[n['name'] for n in nodes])
        root,_,_=partition_exported(ep,(x,),2,regions=children)
        for value in (x,x.flip(0)-5):torch.testing.assert_close(root(value),model(value),atol=0,rtol=0)


if __name__=='__main__':unittest.main()
