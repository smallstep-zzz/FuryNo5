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

    def test_mixed_mask_multiply_preserves_torch_dtype_and_integer_rounding_order(self):
        for integer, floating, reverse in itertools.product((torch.int32,),
                                                           (torch.bfloat16,torch.float32),(False,True)):
            with self.subTest(integer=integer,floating=floating,reverse=reverse):
                x=torch.full((1,16,1024),1.5,dtype=floating)
                mask=torch.tensor([257,259,-257,-259,0,1,-1,513]*2,dtype=integer).reshape(1,16,1)
                args=[mask,x] if reverse else [x,mask]
                program=build_pointwise('mul',[_tensor(v,str(i)) for i,v in enumerate(args)])
                expected=args[0]*args[1]
                self.assertEqual(program.shape,tuple(expected.shape))
                self.assertEqual(program.dtype,str(expected.dtype).removeprefix('torch.'))
                self.assertTrue(torch.equal(expected,x*mask.to(floating)))
                self.assertIn('ve.exec(%0 to_f31)',program.dsl)
                self.assertIn('read(c'+str(int(not reverse))+')',program.dsl)
                self.assertLess(program.dsl.index('write.to('),program.dsl.index('ve.exec(%0 * %1)'))
                if floating==torch.bfloat16:
                    self.assertEqual(expected[0,0,0].item(),384.)
                    self.assertEqual((x.float()*mask.float()).bfloat16()[0,0,0].item(),386.)

    def test_nonscalar_integer_promotion_covers_vector_tails_and_broadcasts(self):
        for size in (2,3,7,17,33,65):
            shapes=[((size,),(size,)),((size,),(1,)),((1,size),(size,1)),
                    ((size,1),(size,3)),((1,2),(size,1,1)),
                    ((1,1,size,1),(2,1,1,3)),((1,1,1,size,1),(2,1,1,1,3))]
            for integer_shape,float_shape in shapes:
                with self.subTest(integer=integer_shape,floating=float_shape):
                    integer=torch.full(integer_shape,257,dtype=torch.int32)
                    floating=torch.full(float_shape,1.5,dtype=torch.bfloat16)
                    for args in ((floating,integer),(integer,floating)):
                        program=build_pointwise('mul',[_tensor(v,str(i)) for i,v in enumerate(args)])
                        actual=args[0]*args[1]
                        self.assertEqual(program.shape,tuple(actual.shape))
                        self.assertTrue(torch.equal(actual,torch.full_like(actual,384.)))

    def test_integer_arithmetic_scalar_fastpath_and_unsupported_mixed_ops_stay_guarded(self):
        integer=_tensor(torch.empty(2,8,dtype=torch.int32),'integer')
        floating=_tensor(torch.empty(2,8,dtype=torch.bfloat16),'floating')
        for operation,specs,attrs in [('mul',[integer,integer],{}),('add',[floating,integer],{}),
                                      ('sub',[integer,floating],{}),('neg',[integer],{}),
                                      ('mul',[integer],{'scalar':1.5}),
                                      ('mul',[floating,integer|{'shape':[1],'stride':[1]}],{}),
                                      ('mul',[floating,integer|{'dtype':'int64'}],{}),
                                      ('mul',[floating,integer|{'dtype':'bool'}],{}),
                                      ('cast',[integer],{'dtype':'int64'})]:
            with self.subTest(operation=operation,specs=specs),self.assertRaises(ValueError):
                build_pointwise(operation,specs,attrs)
        x=torch.full((8,),1.5,dtype=torch.bfloat16);scalar=torch.tensor([257],dtype=torch.int32)
        self.assertEqual((x*scalar)[0].item(),386.)
        self.assertEqual((x*scalar.bfloat16())[0].item(),384.)

    def test_mixed_mask_plan_checks_original_output_precision_before_compile(self):
        try:import fxbx,fxbex
        except ImportError:self.skipTest('optional matching fxbX consumer')
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tplmachine.graph_capture import capture_for_export
        from tplmachine.execution_plan import export_model
        class Model(torch.nn.Module):
            def forward(self,x,mask):return x*mask
        args=(torch.empty(1,16,1024,dtype=torch.bfloat16),torch.empty(1,16,1,dtype=torch.int32))
        exported=capture_for_export(Model(),args)
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_groups',side_effect=RuntimeError('before compile')) as compile:
            with self.assertRaisesRegex(RuntimeError,'before compile'):
                export_model(exported,args,Path(d)/'model.fxb',compile_workers=1,
                             source_metadata={'architecture':'MixedMaskContractProbe'})
            group=compile.call_args.args[0][0]
            self.assertEqual(group['output_spec']['dtype'],'bfloat16')
            self.assertEqual([s['dtype'] for s in group['specs']],['bfloat16','int32'])
        node=next(n for n in exported.graph.nodes if str(n.target)=='aten.mul.Tensor')
        node.meta['val']=torch.empty(1,16,1024,dtype=torch.float32)
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_groups') as compile:
            with self.assertRaisesRegex(ValueError,'pointwise PyTorch output contract differs'):
                export_model(exported,args,Path(d)/'model.fxb',compile_workers=1,
                             source_metadata={'architecture':'MixedMaskContractProbe'})
            compile.assert_not_called()


@unittest.skipIf(torch is None,'optional PyTorch')
class CastRules(unittest.TestCase):
    def test_explicit_integer_float_cast_boundaries_preserve_target_contract(self):
        values=[-2**31,2**31-1,-16777217,16777217,-259,-257,0,257,259,513]
        for source,target in itertools.product((torch.int32,torch.int64),(torch.bfloat16,torch.float32)):
            with self.subTest(source=source,target=target):
                integer=torch.tensor(values,dtype=source)
                expected=integer.to(target)
                if source==torch.int64:
                    with self.assertRaisesRegex(ValueError,'BF16/FP32'):
                        build_pointwise('cast',[_tensor(integer,'x')],{'dtype':str(target).removeprefix('torch.')})
                else:
                    program=build_pointwise('cast',[_tensor(integer,'x')],{'dtype':str(target).removeprefix('torch.')})
                    self.assertEqual(program.shape,tuple(expected.shape))
                    self.assertEqual(program.dtype,str(expected.dtype).removeprefix('torch.'))
                    self.assertIn('ve.exec(%0 to_f31)',program.dsl)
                    self.assertEqual(program.dsl.count('ve.exec'),1)
                expected_tail=[-260.,-256.,0.,256.,260.,512.] if target==torch.bfloat16 else [-259.,-257.,0.,257.,259.,513.]
                self.assertEqual(expected[-6:].tolist(),expected_tail)
        high=torch.tensor([2**31+1,2**40+1,2**60+1,2**63-1,-2**63],dtype=torch.int64)
        for target in (torch.bfloat16,torch.float32):
            self.assertEqual(high.to(target).tolist(),[float(2**31),float(2**40),float(2**60),float(2**63),-float(2**63)])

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

    def test_type_as_uses_reference_dtype_without_reading_reference_values(self):
        from tplmachine.pointwise_rules import TARGETS,pointwise_request
        class Cast(torch.nn.Module):
            def forward(self,x,reference):return x.type_as(reference)
        for source,target in itertools.product((torch.bfloat16,torch.float32),repeat=2):
            programs=[]
            for reference in (torch.empty(3,dtype=target),torch.empty(3,5,dtype=target).t()):
                x=torch.empty(2,7,dtype=source)
                ep=torch.export.export(Cast(),(x,reference),strict=False)
                node=next(n for n in ep.graph.nodes if str(n.target)=='aten.type_as.default')
                operands,attrs=pointwise_request(node)
                self.assertEqual(operands,[node.args[0]])
                self.assertEqual(attrs,{'dtype':str(target).removeprefix('torch.')})
                spec=_tensor(operands[0].meta['val'],'x')
                program=build_pointwise(TARGETS[str(node.target)],[spec],attrs)
                self.assertEqual(program.shape,tuple(x.shape));self.assertEqual(program.dtype,attrs['dtype'])
                self.assertEqual(program.dsl.count('read(p0)'),1);self.assertNotIn('p1',program.dsl)
                self.assertNotIn('ve.exec',program.dsl);programs.append(program)
            self.assertEqual(programs[0],programs[1])

    def test_type_as_requires_qualified_tensor_metadata_and_target_precision(self):
        from types import SimpleNamespace
        from tplmachine.pointwise_rules import pointwise_request
        source=SimpleNamespace(meta={'val':torch.empty(2,7)})
        def request(reference,**kwargs):
            node=SimpleNamespace(target='aten.type_as.default',args=(source,reference),kwargs=kwargs)
            return pointwise_request(node)
        sparse=torch.sparse_coo_tensor(torch.tensor([[0]]),torch.ones(1),(3,))
        for value in (None,torch.empty(3,device='meta'),sparse):
            with self.assertRaisesRegex(ValueError,'tensor metadata'):
                request(SimpleNamespace(meta={'val':value}))
        reference=SimpleNamespace(meta={'val':torch.empty(3)})
        with self.assertRaisesRegex(ValueError,'without attributes'):request(reference,dtype=torch.float32)
        operands,attrs=request(SimpleNamespace(meta={'val':torch.empty(3,dtype=torch.int64)}))
        with self.assertRaisesRegex(ValueError,'BF16/FP32'):
            build_pointwise('cast',[_tensor(operands[0].meta['val'],'x')],attrs)

    def test_type_as_plan_keeps_reference_out_of_kernel_operands(self):
        try:import fxbx,fxbex
        except ImportError:self.skipTest('optional matching fxbX consumer')
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from tplmachine.execution_plan import export_model
        class Model(torch.nn.Module):
            def forward(self,x,reference):return x.type_as(reference)
        args=(torch.empty(2,3,7),torch.empty(5,dtype=torch.bfloat16))
        with tempfile.TemporaryDirectory() as d,patch('tplmachine.execution_plan._compile_groups',side_effect=RuntimeError('before compile')) as compile:
            with self.assertRaisesRegex(RuntimeError,'before compile'):
                export_model(Model(),args,Path(d)/'model.fxb',compile_workers=1)
            groups=compile.call_args.args[0]
            self.assertEqual([g['pointwise']['operation'] for g in groups],['cast'])
            self.assertEqual(groups[0]['operands'],['x'])
            self.assertEqual(groups[0]['pointwise']['attributes'],{'dtype':'bfloat16'})
            self.assertEqual(len(groups[0]['specs']),1)

@unittest.skipIf(torch is None,'optional PyTorch')
class ElementaryRules(unittest.TestCase):
    def test_exp_preserves_static_input_precision_and_uses_public_ve_primitive(self):
        from tplmachine.pointwise_rules import RESEARCH_TARGETS,pointwise_request
        class Exp(torch.nn.Module):
            def forward(self,x):return torch.exp(x)
        for dtype in (torch.bfloat16,torch.float32):
            x=torch.empty(2,3,7,dtype=dtype)
            ep=torch.export.export(Exp(),(x,),strict=False)
            node=next(n for n in ep.graph.nodes if str(n.target)=='aten.exp.default')
            operands,attrs=pointwise_request(node)
            spec=_tensor(operands[0].meta['val'],'x')
            program=build_pointwise(RESEARCH_TARGETS[str(node.target)],[spec],attrs)
            self.assertEqual(program.shape,tuple(x.shape));self.assertEqual(program.dtype,str(dtype).removeprefix('torch.'))
            self.assertIn('%1 = ve.exec(exp %0)',program.dsl)
            with self.assertRaises(ValueError):build_pointwise('exp',[spec],{'dtype':'bfloat16'})
            with self.assertRaises(ValueError):build_pointwise('exp',[spec,spec])
        with self.assertRaisesRegex(ValueError,'BF16/FP32'):
            build_pointwise('exp',[_tensor(torch.empty(7,dtype=torch.int64),'x')])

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
    def test_strict_exp_candidate_is_not_a_default_rule(self):
        from tplmachine.pointwise_rules import TARGETS,RESEARCH_TARGETS
        self.assertNotIn('aten.exp.default',TARGETS)
        self.assertEqual(RESEARCH_TARGETS['aten.exp.default'],'exp')
    def test_single_edf_and_plan_share_a_single_input_two_read_program(self):
        from unittest.mock import patch
        from tplmachine.tcl_edf import export_single_aten
        class M(torch.nn.Module):
            def forward(self,x):return torch.nn.functional.gelu(x)
        args=(torch.ones(2,4,8,dtype=torch.bfloat16),);ep=torch.export.export(M(),args,strict=False);token=object()
        import tplmachine.tcl_compiler  # Load before sys.modules snapshot to avoid leaking a stale mock target.
        import sys,types
        parent=types.ModuleType('furiosa');child=types.ModuleType('furiosa.tcl');parent.tcl=child
        with patch.dict(sys.modules,{'furiosa':parent,'furiosa.tcl':child}),patch('tplmachine.tcl_compiler.compile_source',return_value=token) as compile:
            self.assertIs(export_single_aten(ep,args),token)
            self.assertEqual(len(compile.call_args.args[1]['inputs']),1)
            self.assertEqual(compile.call_args.args[0].count('read(p0)'),2)
