"""Rule admission only; genuine NPU evidence lives in hardware probes."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
try:
 import torch
except ImportError:
 torch=None
from tplmachine.execution_plan import export_model
from tplmachine.graph_rope import collect_partial_rope


def rotate(x,c,s):
    r=c.shape[-1];a=x[...,:r];tail=x[...,r:]
    half=torch.cat((-a[...,r//2:],a[...,:r//2]),-1)
    return torch.cat((a*c.unsqueeze(1)+half*s.unsqueeze(1),tail),-1)


@unittest.skipIf(torch is None,'optional PyTorch')
class RepairRules(unittest.TestCase):
    def setUp(self):
        try:import fxbx
        except ImportError:self.skipTest("optional matching fxbX consumer")
    def compile(self,request):
        _,specs,*_=request
        return {'edf_path':'test-only.edf','edf_sha256':'a'*64,'abi':{'inputs':['arg']*len(specs),'outputs':['result']},
            'expected_num_fusion':8,'inputs':[{'user_index':i} for i in range(len(specs))],
            'compatibility':{'torch':'fixture'},'compiler_identity':{'version':'fixture','revision':'fixture'},'compile_reused':False}
    def test_both_shared_factor_rope_regions_are_admitted(self):
        class Model(torch.nn.Module):
            def forward(self,x,k,c,s):return rotate(x,c,s),rotate(k,c,s)
        args=tuple(torch.randn(*shape,dtype=torch.bfloat16) for shape in ((1,4,8,32),(1,2,8,32),(1,8,16),(1,8,16)))
        ep=torch.export.export(Model(),args,strict=False);records,consumed=collect_partial_rope(ep.graph)
        self.assertEqual(len(records),2);self.assertTrue(any(str(n.target)=='aten.unsqueeze.default' for n in consumed))
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}):
            r=export_model(Model(),args,Path(d)/'m.fxb',compile_workers=1)
            self.assertEqual(r['regions'],2)
            self.assertEqual([c.args[0][0] for c in compile.call_args_list],['partial_rope','partial_rope'])
    def test_altered_math_and_escaping_internal_value_are_not_matched(self):
        class Changed(torch.nn.Module):
            def forward(self,x,c,s):
                r=c.shape[-1];a=x[...,:r];half=torch.cat((-a[...,r//2:],a[...,:r//2]),-1)
                return torch.cat((torch.add(a*c.unsqueeze(1),half*s.unsqueeze(1),alpha=2),x[...,r:]),-1)
        class Escaped(torch.nn.Module):
            def forward(self,x,c,s):
                r=c.shape[-1];a=x[...,:r];half=torch.cat((-a[...,r//2:],a[...,:r//2]),-1)
                return torch.cat((a*c.unsqueeze(1)+half*s.unsqueeze(1),x[...,r:]),-1),a
        args=tuple(torch.randn(*shape,dtype=torch.bfloat16) for shape in ((1,4,8,32),(1,8,16),(1,8,16)))
        for cls in (Changed,Escaped):
            ep=torch.export.export(cls(),args,strict=False)
            self.assertFalse(collect_partial_rope(ep.graph)[0])
    def test_iota_has_no_fake_runtime_input(self):
        class Model(torch.nn.Module):
            def forward(self):return torch.arange(16,dtype=torch.int64)
        with patch('fxbx.ExecutionFXB.supports_zero_input_kernels',True,create=True),tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}) as writer:
            export_model(Model(),(),Path(d)/'m.fxb',compile_workers=1)
            self.assertEqual(compile.call_args.args[0][0],'iota')
            self.assertEqual(writer.call_args.args[0]['entries']['forward']['inputs'],[])
    def test_conv1d_uses_typed_geometry_and_rejects_groups(self):
        x=torch.randn(1,2,9,dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_kernel',side_effect=self.compile) as compile,patch('tplmachine.fxb_export.execution_fxb.export_execution_plan',return_value={}):
            model=torch.nn.Conv1d(2,3,3,padding=1,stride=2).bfloat16().eval().requires_grad_(False)
            export_model(model,(x,),Path(d)/'m.fxb',compile_workers=1)
            self.assertEqual(compile.call_args.args[0][0],'conv1d')
            self.assertEqual(compile.call_args.args[0][3]['stride'],2)
            compile.reset_mock()
            grouped=torch.nn.Conv1d(2,4,3,padding=1,groups=2).bfloat16().eval().requires_grad_(False)
            with self.assertRaisesRegex(ValueError,'unresolved nodes'):
                export_model(grouped,(x,),Path(d)/'bad.fxb',compile_workers=1)
            compile.assert_not_called()
