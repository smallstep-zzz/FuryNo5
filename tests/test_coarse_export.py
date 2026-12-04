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


if __name__=='__main__':unittest.main()
