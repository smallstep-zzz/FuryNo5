from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tplmachine.fp32_contraction import build_fp32_contraction, compile_fp32_contraction
from tplmachine.tcl_layout import _strides


def spec(shape, dtype='float32'):
    return {'shape':list(shape),'stride':list(_strides(shape)),'dtype':dtype}


class FP32ContractionTests(unittest.TestCase):
    def test_aligned_geometry_uses_public_vector_contraction_without_downcast(self):
        for batch in ((),(2,),(1,16),(1,16,1)):
            p=build_fp32_contraction([spec(batch+(64,128)),spec(batch+(128,64))])
            self.assertEqual(p.shape,batch+(64,64))
            self.assertEqual(p.strategy,'fused')
            self.assertIn('tk.EinsumByVe',p.dsl)
            self.assertIn('+ t[K]',p.dsl)
            self.assertNotIn('bf16',p.dsl)
            self.assertNotIn('Dpe',p.dsl)
            self.assertNotIn('to_',p.dsl)

    def test_irregular_geometry_materializes_axes_before_vector_reduction(self):
        p=build_fp32_contraction([spec((1,2,3,4)),spec((1,2,4,5))])
        self.assertEqual(p.shape,(1,2,3,5))
        self.assertEqual(p.strategy,'materialized')
        self.assertEqual(p.dsl.count('tk.TensorOperation('),3)
        self.assertIn('tk.ReduceByVe',p.dsl)
        self.assertIn('right: [B0, B1, N, K]/f32',p.dsl)
        self.assertEqual(build_fp32_contraction([spec((8,8)),spec((8,8))],{'strategy':'materialized'}).strategy,'materialized')

    def test_rejects_unsupported_precision_broadcast_stride_and_budget(self):
        cases=[([],{}),([spec((8,8))],{}),
               ([spec((8,8),'bfloat16'),spec((8,8))],{}),
               ([spec((8,8)),spec((4,8))],{}),
               ([spec((2,8,8)),spec((1,8,8))],{}),
               ([spec((8,8))|{'stride':[1,8]},spec((8,8))],{}),
               ([spec((True,8)),spec((8,8))],{}),
               ([spec((0,8)),spec((8,8))],{}),
               ([spec((1,)*6),spec((1,)*6)],{}),
               ([spec((4096,4096)),spec((4096,4096))],{}),
               ([spec((8,8)),spec((8,8))],{'strategy':'unknown'}),
               ([spec((8,8)),spec((8,8))],{'dtype':'bfloat16'})]
        for specs,attrs in cases:
            with self.subTest(specs=specs,attrs=attrs),self.assertRaises(ValueError):
                build_fp32_contraction(specs,attrs)

    def test_compile_contract_records_fp32_vector_strategy_and_uses_existing_compiler(self):
        specs=[spec((8,16)),spec((16,8))];token=object()
        with patch('tplmachine.tcl_compiler.compile_source',return_value=SimpleNamespace(contract=token)) as compile:
            actual=compile_fp32_contraction(specs,artifact_root='private')
        self.assertIs(actual,token)
        source,contract=compile.call_args.args
        self.assertEqual(source,build_fp32_contraction(specs).dsl)
        identity=contract['source_identity']
        self.assertEqual((identity['input_dtype'],identity['accumulator_dtype'],identity['compute_engine'],identity['strategy']),
                         ('float32','float32','vector','fused'))
        self.assertEqual(contract['outputs'][0]['shape'],[8,8])
        self.assertEqual(compile.call_args.kwargs,{'artifact_root':'private'})


if __name__=='__main__':unittest.main()
