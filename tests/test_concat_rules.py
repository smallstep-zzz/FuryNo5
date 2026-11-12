import itertools,unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

from tplmachine.concat_rules import build_concat,compile_concat,concat_request
from tplmachine.edf_export import _tensor


@unittest.skipIf(torch is None, 'optional PyTorch')
class ConcatRules(unittest.TestCase):
    def test_explicit_suffix_packing_preserves_the_four_dimensional_abi(self):
        specs = [_tensor(torch.empty(1, 16, height, 72, dtype=torch.float32), f'input{i}')
                 for i, height in enumerate((8, 4))]
        program = build_concat(specs, {'dim': 2, 'pack_suffix': True})
        self.assertEqual(program.shape, (1, 16, 12, 72))
        self.assertIn('T0=576, T1=288, F=864', program.dsl)
        self.assertIn('concat([v0, v1])', program.dsl)
        self.assertIn('y: [A0, A1, C, A3]', program.dsl)

    def test_packed_axis_semantics_and_output_abi_match_torch(self):
        from math import prod
        for rank in range(1, 6):
            for dim,dtype in itertools.product(range(rank), (torch.bfloat16,torch.float32)):
                shapes=[]
                for width in (1,2,5):
                    shape=[(1,3,2,1,7)[i] for i in range(rank)];shape[dim]=width;shapes.append(shape)
                values=[(torch.arange(prod(shape),dtype=torch.float32).reshape(shape)+i*.00390625).to(dtype)
                        for i,shape in enumerate(shapes)]
                specs=[_tensor(value,f'input{i}') for i,value in enumerate(values)]
                program=build_concat(specs,{'dim':dim})
                expected=torch.cat(values,dim)
                self.assertEqual(program.shape,tuple(expected.shape))
                self.assertEqual(program.dtype,str(expected.dtype).removeprefix('torch.'))
                self.assertEqual(program,build_concat(specs,{'dim':dim-rank}))
                prefix,suffix=prod(shapes[0][:dim]),prod(shapes[0][dim+1:])
                packed=torch.cat([value.reshape(prefix,shape[dim],suffix) for value,shape in zip(values,shapes)],1)
                torch.testing.assert_close(packed.reshape(program.shape),expected,atol=0,rtol=0)
                self.assertIn('concat([v0, v1, v2])',program.dsl)
                self.assertIn('tk.TensorOperation',program.dsl);self.assertNotIn('ve.exec',program.dsl)

    def test_requests_flatten_tensor_lists_without_losing_dim(self):
        values=[object(),object()]
        def request(args,kwargs=None):
            return concat_request(SimpleNamespace(target='aten.cat.default',args=args,kwargs=kwargs or {}))
        self.assertEqual(request((values,)),(values,{'dim':0}))
        self.assertEqual(request((tuple(values),-1)),(values,{'dim':-1}))
        self.assertEqual(request((values,),{'dim':1}),(values,{'dim':1}))
        for args,kwargs in (((),{}),((values,0,1),{}),(([],),{}),((object(),),{}),
                            ((values,0),{'dim':0}),((values,),{'out':None}),((values,True),{})):
            with self.assertRaises(ValueError):request(args,kwargs)

    def test_precision_shape_stride_and_memory_guards_fail_closed(self):
        spec=_tensor(torch.empty(2,3,7),'x')
        for specs,attrs in (([],{'dim':0}),([spec,spec|{'dtype':'bfloat16'}],{'dim':0}),
                ([spec|{'dtype':'int64'}],{'dim':0}),([spec|{'shape':[]}],{'dim':0}),
                ([spec|{'shape':[1]*6,'stride':[1]*6}],{'dim':0}),
                ([spec|{'shape':[2,0,7]}],{'dim':0}),([spec|{'shape':[2,'N',7]}],{'dim':0}),
                ([spec|{'shape':[True,3,7]}],{'dim':0}),([spec|{'stride':[1,2,6]}],{'dim':0}),
                ([spec|{'stride':[21,7]}],{'dim':0}),([spec|{'stride':[21,7,True]}],{'dim':0}),
                ([spec,spec|{'shape':[2,4,7],'stride':[28,7,1]}],{'dim':0}),
                ([spec],{'dim':3}),([spec],{'dim':-4}),([spec],{'dim':True}),
                ([spec],{'dim':0,'dtype':'bfloat16'})):
            with self.assertRaises(ValueError):build_concat(specs,attrs)
        large={'shape':[1<<24], 'stride':[1], 'dtype':'float32'}
        with self.assertRaisesRegex(ValueError,'128 MiB'):build_concat([large],{'dim':0})

    def test_single_input_and_singleton_strides_keep_one_copy_and_exact_dtype(self):
        spec=_tensor(torch.empty(2,1,7),'x')
        program=build_concat([spec|{'stride':[7,1000,1]}],{})
        self.assertEqual(program,build_concat([spec],{'dim':0}))
        self.assertNotIn('concat([',program.dsl)
        self.assertEqual(program.dsl.count('read(joined)'),1)
        self.assertEqual(program.dtype,'float32')

    def test_compile_contract_preserves_order_and_external_shapes(self):
        specs=[_tensor(torch.empty(shape,dtype=torch.float32),name) for shape,name in (((2,1,7),'left'),((2,3,7),'right'))]
        token=object()
        with patch('tplmachine.tcl_compiler.compile_source',return_value=SimpleNamespace(contract=token)) as compile:
            self.assertIs(compile_concat(specs,{'dim':-2},artifact_root='fixture'),token)
        source,contract=compile.call_args.args
        self.assertEqual([s['shape'] for s in contract['inputs']],[[2,1,7],[2,3,7]])
        self.assertEqual([s['name'] for s in contract['inputs']],['p0','p1'])
        self.assertEqual([s['user_index'] for s in contract['inputs']],[0,1])
        self.assertEqual(contract['outputs'],[{'name':'y','shape':[2,4,7],'dtype':'float32','stride':[28,7,1]}])
        self.assertEqual(contract['source_identity']['dim'],1)
        self.assertIn('y: [A0, C, A2]/f32 = reshape(copied)',source)
        self.assertEqual(compile.call_args.kwargs,{'artifact_root':'fixture'})
