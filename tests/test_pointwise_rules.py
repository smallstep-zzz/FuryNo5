import itertools,unittest
try:
 import torch
except ImportError:
 torch=None
from tplmachine.pointwise_rules import build_pointwise, _coalesced_axes
from tplmachine.edf_export import _tensor

@unittest.skipIf(torch is None,'optional PyTorch')
class PointwiseRules(unittest.TestCase):
    def test_large_fp32_axes_merge_without_changing_public_geometry(self):
        x = _tensor(torch.empty(1,16,257,257), 'x')
        bias = _tensor(torch.empty(1,1,257,257), 'bias')
        mul = build_pointwise('mul', [x], {'scalar': .125})
        self.assertEqual(mul.shape, (1,16,257,257))
        self.assertIn('C0=1056784', mul.dsl)
        self.assertIn('g0: [C0]/f32 = reshape(p0)', mul.dsl)
        self.assertIn('y: [A0, A1, A2, A3]/f32 = reshape(packed)', mul.dsl)
        for args in ([x,bias], [bias,x]):
            add = build_pointwise('add', args)
            self.assertEqual(add.shape, mul.shape)
            self.assertIn('C0=16, C1=66049', add.dsl)
            self.assertIn('assert C1 == 66049', add.dsl)
            self.assertIn('tk.Elementwise(', add.dsl)

    def test_coalescing_retains_broadcast_boundaries_and_existing_precision_routes(self):
        self.assertEqual(_coalesced_axes(['a','b','c'], [['a','b','c'],['b','c']],
                                        {'a':16,'b':257,'c':257}),
                         ([['a'],['b','c']], [[0,1],[1]]))
        self.assertIsNone(_coalesced_axes(['a','b','c'], [['a','c'],['b']],
                                         {'a':16,'b':257,'c':257}))
        self.assertIsNone(_coalesced_axes(['a','b'], [['a','b'],[]], {'a':1024,'b':1024}))
        for dtype in (torch.bfloat16,):
            x = _tensor(torch.empty(1,16,257,257,dtype=dtype), 'x')
            self.assertNotIn('C0=', build_pointwise('mul',[x],{'scalar':.125}).dsl)
        small = _tensor(torch.empty(1,16,17,17), 'small')
        self.assertNotIn('C0=', build_pointwise('mul',[small],{'scalar':.125}).dsl)

    def test_coalesced_addressing_matches_broadcast_with_internal_and_unit_axes(self):
        from math import prod
        shape = (1,2,3,5,7)
        axes = [f'a{i}' for i in range(len(shape))]
        sizes = dict(zip(axes, shape))
        for other in ((1,1,3,5,7),(1,2,1,5,7),(1,1,1,5,7),(1,2,3,1,1)):
            x = torch.arange(prod(shape),dtype=torch.float32).reshape(shape)
            y = torch.arange(prod(other),dtype=torch.float32).reshape(other)
            for operands in ((x,y),(y,x)):
                roles = [[axis for axis,n,total in zip(axes,t.shape,shape) if n == total]
                         for t in operands]
                groups, packed = _coalesced_axes(axes, roles, sizes)
                compact_shape = [prod(sizes[a] for a in group) for group in groups]
                values = [tensor.reshape([n if i in indices else 1 for i,n in enumerate(compact_shape)])
                          for tensor,indices in zip(operands,packed)]
                self.assertTrue(torch.equal((values[0]+values[1]).reshape(shape),operands[0]+operands[1]))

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
        for op,attrs in [('add',{'alpha':2}),('mul',{'alpha':1}),('div',{'rounding_mode':'floor'})]:
            with self.assertRaises(ValueError):build_pointwise(op,[spec,spec],attrs)
        with self.assertRaisesRegex(ValueError, 'FP32'):
            build_pointwise('div',[spec,spec|{'dtype':'bfloat16'}])
        for change in ({'dtype':'int64'},{'stride':[1,2]},{'shape':[0,8]}):
            with self.assertRaises(ValueError):build_pointwise('neg',[spec|change])

    def test_static_rank6_pointwise_preserves_broadcast_shape_and_rejects_unpacked_rank(self):
        a=torch.empty(1,5,4,1,2,2)
        b=torch.empty(1,5,1,1,1,2)
        result=build_pointwise('div',[_tensor(a,'a'),_tensor(b,'b')])
        self.assertEqual(result.shape,tuple((a/b).shape))
        self.assertIn('reshape(packed)',result.dsl)
        wide=_tensor(torch.empty(2,2,2,2,2,2),'wide')
        with self.assertRaisesRegex(ValueError,'singleton'):
            build_pointwise('div',[wide,wide])
    def test_digest_source_not_dependent_on_fx_names(self):
        a=_tensor(torch.empty(2,8),'left');b=_tensor(torch.empty(8),'right')
        self.assertEqual(build_pointwise('add',[a,b]),build_pointwise('add',[a|{'name':'other'},b]))

    def test_elementwise_reads_full_operand_first_without_reversing_abi_or_arithmetic(self):
        weight = _tensor(torch.empty(1024, dtype=torch.bfloat16), 'weight')
        activation = _tensor(torch.empty(1, 16, 1024, dtype=torch.bfloat16), 'activation')
        for operation, symbol in (('add', '+'), ('sub', '-'), ('mul', '*')):
            with self.subTest(operation=operation):
                program = build_pointwise(operation, [weight, activation])
                self.assertIn('p0: [A2]/bf16,\n    p1: [A0, A1, A2]/bf16', program.dsl)
                self.assertIn('tk.Elementwise(', program.dsl)
                self.assertIn('%0 = read(p1)\n        %1 = read(p0)', program.dsl)
                self.assertIn(f've.exec(%1 {symbol} %0)', program.dsl)
                full_first = build_pointwise(operation, [activation, weight])
                self.assertIn('%0 = read(p0)\n        %1 = read(p1)', full_first.dsl)
                self.assertIn(f've.exec(%0 {symbol} %1)', full_first.dsl)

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
                expression = 've.exec(%1 * %0)' if reverse else 've.exec(%0 * %1)'
                self.assertLess(program.dsl.index('write.to('),program.dsl.index(expression))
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

    def test_integer_promotion_before_broadcast_add_and_sub(self):
        integer = torch.tensor([4097, 4095, 16777217, -(2**31)], dtype=torch.int32).reshape(1, 4, 1)
        for dtype, operation, reverse in itertools.product(
                (torch.bfloat16, torch.float32), ('add', 'sub'), (False, True)):
            floating = torch.tensor([-4096., 4096., -16777216., 2**31], dtype=dtype)
            floating = floating.reshape(1, 4, 1).expand(1, 4, 3).clone()
            args = (integer, floating) if reverse else (floating, integer)
            program = build_pointwise(operation, [_tensor(x, str(i)) for i, x in enumerate(args)])
            op = getattr(torch, operation)
            expected = op(*args)
            self.assertTrue(torch.equal(expected, op(*(x.to(dtype) for x in args))))
            self.assertEqual(program.shape, tuple(expected.shape))
            self.assertEqual(program.dtype, str(dtype).removeprefix('torch.'))
            self.assertIn('ve.exec(%0 to_f31)', program.dsl)
            expected_order = '%1 - %0' if reverse else '%0 - %1'
            if operation == 'sub':
                self.assertIn(expected_order, program.dsl)

    def test_strided_integer_operand_is_packed_in_execution_plan(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tplmachine.execution_plan import export_model
        try:
            import fxbx
        except ImportError:
            self.skipTest('optional matching fxbX consumer')

        class Model(torch.nn.Module):
            def forward(self, value, offsets):
                return value - offsets.transpose(0, 1)

        args = (torch.zeros(16, 8), torch.arange(128, dtype=torch.int32).reshape(8, 16))
        with TemporaryDirectory() as directory:
            output = Path(directory) / 'strided.fxb'
            report = export_model(Model(), args, output, preflight_only=True)
            self.assertEqual(report['status'], 'admitted_not_compiled')
            self.assertEqual(report['regions'], 2)

    def test_integer_arithmetic_scalar_fastpath_and_unsupported_mixed_ops_stay_guarded(self):
        integer=_tensor(torch.empty(2,8,dtype=torch.int32),'integer')
        floating=_tensor(torch.empty(2,8,dtype=torch.bfloat16),'floating')
        for operation,specs,attrs in [('mul',[integer,integer],{}),('add',[integer,integer],{}),
                                      ('sub',[integer,integer],{}),('neg',[integer],{}),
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

@unittest.skipIf(torch is None,'optional PyTorch')
class LogicalDeviceCastTests(unittest.TestCase):
    def node(self, *, device='cpu', source=None, output=None, **kwargs):
        from types import SimpleNamespace
        source=torch.empty(2,7,dtype=torch.bfloat16) if source is None else source
        output=torch.empty(2,7,dtype=torch.float32) if output is None else output
        return SimpleNamespace(target='aten._to_copy.default',
            args=(SimpleNamespace(meta={'val':source}),),
            kwargs={'dtype':torch.float32,'device':device,**kwargs},meta={'val':output})

    def test_same_logical_cpu_device_normalizes_only_proved_redundant_attribute(self):
        from tplmachine.pointwise_rules import pointwise_request
        for device in ('cpu',torch.device('cpu')):
            node=self.node(device=device)
            operands,attrs=pointwise_request(node)
            self.assertEqual(operands,[node.args[0]])
            self.assertEqual(attrs,{'dtype':'float32'})
            program=build_pointwise('cast',[_tensor(operands[0].meta['val'],'x')],attrs)
            self.assertEqual(program.dtype,'float32')
            self.assertEqual(program.shape,(2,7))
            self.assertNotIn('ve.exec',program.dsl)
            self.assertIn('device',node.kwargs)

    def test_actual_exported_same_cpu_cast_preserves_source_and_output_metadata(self):
        from tplmachine.pointwise_rules import pointwise_request
        class Model(torch.nn.Module):
            def forward(self,x):return x.to(dtype=torch.float32,device='cpu')
        exported=torch.export.export(Model(),(torch.ones(2,7,dtype=torch.bfloat16),),strict=False)
        nodes=[n for n in exported.graph.nodes if str(n.target)=='aten._to_copy.default']
        if not nodes:self.skipTest('this PyTorch export uses a different cast overload')
        node,=nodes
        self.assertEqual(pointwise_request(node)[1],{'dtype':'float32'})
        self.assertEqual(node.args[0].meta['val'].device,node.meta['val'].device)

    def test_requested_transfers_unknown_devices_and_missing_metadata_remain_rejected(self):
        from tplmachine.pointwise_rules import pointwise_request
        for device in ('cuda:0','meta','cpu:0',None,True,0,'unknown-device'):
            with self.subTest(device=device),self.assertRaises(ValueError):
                pointwise_request(self.node(device=device))
        sparse=torch.sparse_coo_tensor(torch.tensor([[0]]),torch.ones(1),(3,))
        for field in ('source','output'):
            for value in (torch.empty(2,7,device='meta'),sparse,object()):
                with self.subTest(field=field,value=type(value)),self.assertRaises(ValueError):
                    pointwise_request(self.node(**{field:value}))
        for field in ('source','output'):
            node=self.node()
            if field=='source':node.args[0].meta={}
            else:node.meta={}
            with self.assertRaises(ValueError):pointwise_request(node)

    def test_async_and_unknown_attributes_are_not_hidden_by_same_device_normalization(self):
        from tplmachine.pointwise_rules import pointwise_request
        for value in (True,1,None):
            with self.assertRaisesRegex(ValueError,'asynchronous'):
                pointwise_request(self.node(non_blocking=value))
        for attributes in ({'pin_memory':False},{'layout':torch.strided},{'unknown':0}):
            operands,attrs=pointwise_request(self.node(**attributes))
            self.assertTrue(set(attributes)<=set(attrs))
            with self.assertRaisesRegex(ValueError,'explicit BF16/FP32'):
                build_pointwise('cast',[_tensor(operands[0].meta['val'],'x')],attrs)


@unittest.skipIf(torch is None,'optional PyTorch')
class TrigonometricCandidates(unittest.TestCase):
    def test_fp32_sin_cos_use_the_existing_shape_and_dtype_contract_and_public_ve_ops(self):
        from tplmachine.pointwise_rules import TARGETS,RESEARCH_TARGETS,pointwise_request
        from types import SimpleNamespace
        for operation,rank in itertools.product(('sin','cos'),range(1,6)):
            value=torch.empty((2,)*rank,dtype=torch.float32)
            operand=SimpleNamespace(meta={'val':value})
            node=SimpleNamespace(target='aten.'+operation+'.default',args=(operand,),kwargs={})
            operands,attrs=pointwise_request(node)
            program=build_pointwise((TARGETS|RESEARCH_TARGETS)[str(node.target)],[_tensor(v.meta['val'],'x') for v in operands],attrs)
            self.assertEqual(program.shape,tuple(value.shape));self.assertEqual(program.dtype,'float32')
            self.assertIn('ve.exec('+operation+' %0)',program.dsl)
            for specs,attributes in (([_tensor(value,'x')],{'approximate':True}),
                                     ([_tensor(value.to(torch.bfloat16),'x')],{}),
                                     ([_tensor(value.to(torch.int32),'x')],{}),
                                     ([_tensor(value,'x'),_tensor(value,'x')],{})):
                with self.assertRaises(ValueError):build_pointwise(operation,specs,attributes)
        self.assertNotIn('aten.softplus.default',TARGETS)
        self.assertNotIn('aten.exp.default',TARGETS)
        self.assertNotIn('aten.sin.default',TARGETS)
        self.assertNotIn('aten.cos.default',TARGETS)


@unittest.skipIf(torch is None,'optional PyTorch')
class FloatingCastMaterializationTests(unittest.TestCase):
    def test_same_dtype_copies_materialize_and_cross_dtype_conversions_keep_existing_route(self):
        for source,target,rank in itertools.product((torch.float32,torch.bfloat16),
                                                    (torch.float32,torch.bfloat16),range(1,6)):
            value=torch.empty((2,)*rank,dtype=source)
            attrs={'dtype':str(target).removeprefix('torch.')}
            program=build_pointwise('cast',[_tensor(value,'x')],attrs)
            self.assertEqual(program.shape,tuple(value.shape))
            self.assertEqual(program.dtype,attrs['dtype'])
            expected='TensorOperation' if source==target else 'Elementwise'
            self.assertIn('tk.'+expected+'(',program.dsl)
            self.assertEqual(program.dsl.count('read(p0)'),1)
            self.assertNotIn('ve.exec',program.dsl)
            if source==target:self.assertNotIn('tk.Elementwise(',program.dsl)
            else:self.assertNotIn('tk.TensorOperation(',program.dsl)

    def test_integer_cast_and_existing_arithmetic_tactics_remain_unchanged(self):
        integer=_tensor(torch.empty(2,7,dtype=torch.int32),'i')
        floating=_tensor(torch.empty(2,7,dtype=torch.bfloat16),'f')
        for target in ('bfloat16','float32'):
            program=build_pointwise('cast',[integer],{'dtype':target})
            self.assertIn('tk.Elementwise(',program.dsl)
            self.assertIn('ve.exec(%0 to_f31)',program.dsl)
            self.assertNotIn('tk.TensorOperation(',program.dsl)
        for operation,specs,tactic in (('add',[floating,floating],'Elementwise'),
                                      ('mul',[floating,integer],'Elementwise'),
                                      ('gelu',[floating],'Interleaving'),
                                      ('silu',[floating],'Interleaving')):
            program=build_pointwise(operation,specs)
            self.assertIn('tk.'+tactic+'(',program.dsl)
            self.assertNotIn('tk.TensorOperation(',program.dsl)


@unittest.skipIf(torch is None,'optional PyTorch')
class CrossBroadcastTacticTests(unittest.TestCase):
    def test_only_mutual_missing_axes_select_the_public_rank_growing_tactic(self):
        for operation,dtype in itertools.product(('add','sub','mul'),(torch.float32,torch.bfloat16)):
            left=torch.empty(2,3,1,7,dtype=dtype);right=torch.empty(2,1,5,7,dtype=dtype)
            for args in ((left,right),(right,left)):
                program=build_pointwise(operation,[_tensor(v,str(i)) for i,v in enumerate(args)])
                self.assertEqual(program.shape,(2,3,5,7))
                self.assertEqual(program.dtype,str(dtype).removeprefix('torch.'))
                self.assertIn('tk.EinsumByVe(',program.dsl)
                self.assertEqual(program.dsl.count('ve.exec('),1)
        for shapes in (((2,3,5,7),(2,1,1,7)),((2,3,5,7),(2,3,5,7)),((2,3,5,7),(7,)),
                       ((2,3,1,7),(2,3,1,7)),((1,),(2,3,5,7))):
            program=build_pointwise('mul',[_tensor(torch.empty(shape),str(i)) for i,shape in enumerate(shapes)])
            self.assertIn('tk.Elementwise(',program.dsl)
            self.assertNotIn('tk.EinsumByVe(',program.dsl)

    def test_rank_growth_still_preserves_precision_broadcast_and_memory_guards(self):
        left=_tensor(torch.empty(1,2,1,4),'left');right=_tensor(torch.empty(1,1,3,4),'right')
        for args in ([left|{'stride':[8,1,8,2]},right],[left|{'dtype':'float16'},right],
                     [left,right|{'shape':[1,1,3,5],'stride':[15,15,5,1]}]):
            with self.assertRaises(ValueError):build_pointwise('mul',args)
        large=[{'shape':[16,128,1,256],'stride':[32768,256,256,1],'dtype':'float32'},
               {'shape':[16,1,128,256],'stride':[32768,32768,256,1],'dtype':'float32'}]
        with self.assertRaisesRegex(ValueError,'128 MiB'):build_pointwise('mul',large)
