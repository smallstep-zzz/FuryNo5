import itertools,unittest
try:
 import torch
except ImportError:
 torch=None
from tplmachine.pointwise_rules import build_pointwise
from tplmachine.edf_export import _tensor

@unittest.skipIf(torch is None,'optional PyTorch')
class PointwiseRules(unittest.TestCase):
    def test_shape_and_dtype_match_torch_without_computing_values(self):
        count=0
        shapes=[(8,),(1,),(2,8),(1,8),(2,1),(1,2,3,8),(3,1),(1,1,1,1,8)]
        for left,right in itertools.product(shapes,repeat=2):
            for ld,rd in itertools.product((torch.bfloat16,torch.float32),repeat=2):
                args=[torch.empty(left,dtype=ld),torch.empty(right,dtype=rd)]
                specs=[_tensor(v,str(i)) for i,v in enumerate(args)]
                try:expected=args[0]+args[1]
                except RuntimeError:
                    with self.assertRaisesRegex(ValueError,'broadcasting'):build_pointwise('add',specs)
                    continue
                program=build_pointwise('add',specs)
                self.assertEqual(program.shape,tuple(expected.shape));self.assertEqual(program.dtype,str(expected.dtype).removeprefix('torch.'));count+=1
        self.assertGreater(count,100)
    def test_unsupported_precision_attributes_and_views_fail_closed(self):
        spec=_tensor(torch.empty(2,8),'x')
        for op,attrs in [('add',{'alpha':2}),('mul',{'alpha':1}),('div',{})]:
            with self.assertRaises(ValueError):build_pointwise(op,[spec,spec],attrs)
        for change in ({'dtype':'int64'},{'stride':[1,2]},{'shape':[0,8]}):
            with self.assertRaises(ValueError):build_pointwise('neg',[spec|change])
    def test_digest_source_not_dependent_on_fx_names(self):
        a=_tensor(torch.empty(2,8),'left');b=_tensor(torch.empty(8),'right')
        self.assertEqual(build_pointwise('add',[a,b]),build_pointwise('add',[a|{'name':'other'},b]))


@unittest.skipIf(torch is None,'optional PyTorch')
class CastRules(unittest.TestCase):
    def test_cast_overloads_share_one_semantic_family(self):
        from tplmachine.pointwise_rules import TARGETS,pointwise_request
        class M(torch.nn.Module):
            def forward(self,x):return x.float()
        ep=torch.export.export(M(),(torch.ones(8,dtype=torch.bfloat16),),strict=False)
        node=next(n for n in ep.graph.nodes if str(n.target) in TARGETS)
        operands,attrs=pointwise_request(node)
        spec=_tensor(operands[0].meta['val'],'x');program=build_pointwise('cast',[spec],attrs)
        self.assertEqual(program.dtype,'float32');self.assertNotIn('ve.exec',program.dsl)
        with self.assertRaises(ValueError):build_pointwise('cast',[spec],{'dtype':'int32'})

@unittest.skipIf(torch is None,'optional PyTorch')
class ElementaryRules(unittest.TestCase):
    def test_scalar_aliases_and_exponents_use_shared_family(self):
        from tplmachine.pointwise_rules import pointwise_request,TARGETS
        class M(torch.nn.Module):
            def forward(self,x):return (x*1.003).pow(2)+1e-5
        ep=torch.export.export(M(),(torch.ones(2,4,8,dtype=torch.bfloat16),),strict=False)
        for node in ep.graph.nodes:
            if str(node.target) not in TARGETS:continue
            args,attrs=pointwise_request(node)
            program=build_pointwise(TARGETS[str(node.target)],[_tensor(v.meta['val'],v.name) for v in args],attrs)
            self.assertEqual(program.shape,(2,4,8));self.assertEqual(program.dtype,'bfloat16')
        for scalar in (float('nan'),float('inf'),True,10**1000):
            with self.assertRaises(ValueError):build_pointwise('mul',[_tensor(torch.ones(8),'x')],{'scalar':scalar})
    def test_non_square_power_and_approximate_gelu_are_explicit(self):
        from tplmachine.pointwise_rules import pointwise_request,TARGETS
        class Power(torch.nn.Module):
            def forward(self,x):return x.pow(3)
        class Gelu(torch.nn.Module):
            def forward(self,x):return torch.nn.functional.gelu(x,approximate='tanh')
        for model in (Power(),Gelu()):
            ep=torch.export.export(model,(torch.ones(8),),strict=False)
            node=next(n for n in ep.graph.nodes if str(n.target) in TARGETS)
            with self.assertRaises(ValueError):pointwise_request(node)

@unittest.skipIf(torch is None,'optional PyTorch')
class GeluBindingTests(unittest.TestCase):
    def test_single_edf_and_plan_share_a_single_input_two_read_program(self):
        from unittest.mock import patch
        from tplmachine.tcl_edf import export_single_aten
        class M(torch.nn.Module):
            def forward(self,x):return torch.nn.functional.gelu(x)
        args=(torch.ones(2,4,8,dtype=torch.bfloat16),);ep=torch.export.export(M(),args,strict=False);token=object()
        import sys,types
        parent=types.ModuleType('furiosa');child=types.ModuleType('furiosa.tcl');parent.tcl=child
        with patch.dict(sys.modules,{'furiosa':parent,'furiosa.tcl':child}),patch('tplmachine.tcl_compiler.compile_source',return_value=token) as compile:
            self.assertIs(export_single_aten(ep,args),token)
            self.assertEqual(len(compile.call_args.args[1]['inputs']),1)
            self.assertEqual(compile.call_args.args[0].count('read(p0)'),2)
