import itertools,unittest
import torch
from tplmachine.pointwise_rules import build_pointwise
from tplmachine.edf_export import _tensor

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
