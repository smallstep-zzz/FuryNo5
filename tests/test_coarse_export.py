"""One-call coarse entry: capture contract and whole→bisect wiring. Mock compiler only."""
import json
import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('FURY_TEST_TORCH')=='1','explicit Torch oracle opt-in')
class CoarseExport(unittest.TestCase):
    def model(self):
        import torch
        class Block(torch.nn.Module):
            def __init__(self):super().__init__();self.linear=torch.nn.Linear(4,4)
            def forward(self,x):return self.linear(x).relu()+x
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.layers=torch.nn.ModuleList([Block() for _ in range(4)])
            def forward(self,x):
                for layer in self.layers:x=layer(x)
                return x
        torch.manual_seed(0)
        return Model().eval().requires_grad_(False)

    def cases(self):
        import torch
        return {'a':(torch.arange(12.).reshape(3,4),),'b':(torch.arange(12.).reshape(3,4).flip(0)-5,)}

    def test_capture_satisfies_the_builder_checksum_and_bitwise_contract(self):
        import torch
        from tplmachine.coarse_build import capture_data
        from tplmachine.coarse_export import capture_stage
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'captured'
            capture_stage(self.model(),self.cases(),root)
            contract,inputs,outputs=capture_data(root,torch)
            module=torch.export.load(root/'stage.pt2').module()
            for case in contract['cases']:
                torch.testing.assert_close(module(*inputs[case]),outputs[case][0],atol=0,rtol=0)
            with self.assertRaises(ValueError):capture_stage(self.model(),{'a':self.cases()['a']},Path(temp)/'one')

    def test_build_whole_bisects_only_the_failed_leaf_and_never_goes_per_op(self):
        import torch
        from tplmachine.coarse_export import build_whole
        parts=[]
        def compiler(argv,**kwargs):
            out=Path(argv[argv.index('--output')+1]);out.mkdir()
            count=int(argv[argv.index('--parts')+1]);parts.append(count)
            if count==1:
                graph=torch.export.load(Path(argv[argv.index('--captured')+1])/'stage.pt2').module().graph
                mapping={'u0':[n.name for n in graph.nodes if n.op in ('call_function','call_method')]}
            else:
                mapping={f'u{i}':r for i,r in enumerate(json.loads(Path(argv[argv.index('--regions')+1]).read_text()))}
            bad='u0' if count==1 else None
            units={k:{'status':'compiler_rejected' if k==bad else 'compiled_not_executed'} for k in mapping}
            (out/'result.json').write_text(json.dumps({'status':'partial_compilation_failed' if bad else 'compiled_not_executed','units':units}))
            (out/('stage.partial.json' if bad else 'stage.json')).write_text(json.dumps({'source_regions':mapping}))
            return int(bad is not None)
        with tempfile.TemporaryDirectory() as temp:
            code=build_whole(self.model(),self.cases(),Path(temp)/'run',runner=compiler)
            self.assertEqual(code,0);self.assertEqual(parts,[1,2])
            settings=json.loads((Path(temp)/'run'/'porting_settings.json').read_text())
            self.assertEqual(settings['build']['process_memory_limit'],0)
            self.assertEqual(settings['cases']['a'],[{'shape':[3,4],'dtype':'float32'}])
            self.assertIn('torch',settings['environment']['packages'])

    def test_porting_settings_keep_limits_plan_and_furyfast_snapshot(self):
        from tplmachine.coarse_export import build_whole
        def compiler(argv,**kwargs):
            out=Path(argv[argv.index('--output')+1]);out.mkdir()
            (out/'result.json').write_text(json.dumps({'status':'compiled_not_executed','units':{'u0':{'status':'compiled_not_executed'}}}))
            (out/'stage.json').write_text(json.dumps({'source_regions':{'u0':[]}}));return 0
        plan={'schema':'furyfast.split-plan.v1','budget_bytes':1,'rules':[]}
        snap={'schema':'furyfast.settings-snapshot.v1','quant':{'settings':{'avail_gib':100}}}
        with tempfile.TemporaryDirectory() as temp:
            build_whole(self.model(),self.cases(),Path(temp)/'run',runner=compiler,process_memory_limit=100*2**30,
                        thread_schedule=(12,),split_budget=0,split_plan=plan,furyfast=snap)
            s=json.loads((Path(temp)/'run'/'porting_settings.json').read_text())
            self.assertEqual((s['build']['process_memory_limit'],s['build']['thread_schedule'],s['build']['split_budget']),(100*2**30,[12],0))
            self.assertEqual(s['split_plan'],plan);self.assertEqual(len(s['split_plan_sha256']),64)
            self.assertEqual(s['furyfast'],snap)


if __name__=='__main__':unittest.main()
