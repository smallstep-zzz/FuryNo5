import unittest
import torch
from tplmachine.coarse_partition import dispatch_contract, execute_dispatch


class DispatchTests(unittest.TestCase):
    def test_closed_module_dispatch_preserves_multiple_live_outputs(self):
        state=torch.nn.Module()
        state.first=torch.nn.Linear(4,4).eval().requires_grad_(False)
        state.second=torch.nn.Linear(4,3).eval().requires_grad_(False)
        graph=torch.fx.Graph();x=graph.placeholder('x')
        first=graph.call_module('first',(x,));second=graph.call_module('second',(first,))
        graph.output((first,second))
        root=torch.fx.GraphModule(state,graph)
        contract=dispatch_contract(root)
        for x in (torch.randn(2,4),torch.zeros(2,4)):
            actual=execute_dispatch(contract,(x,),dict(root.named_children()))
            for lhs,rhs in zip(actual,root(x)):torch.testing.assert_close(lhs,rhs,atol=0,rtol=0)

    def test_root_tensor_math_and_unbound_constants_are_rejected(self):
        for target in ('math','constant'):
            state=torch.nn.Module();state.register_buffer('fixed',torch.zeros(4))
            graph=torch.fx.Graph();x=graph.placeholder('x')
            y=graph.call_function(torch.ops.aten.add.Tensor,(x,x)) if target=='math' else graph.get_attr('fixed')
            graph.output(y)
            with self.assertRaisesRegex(ValueError,'Unbound state or tensor computation'):
                dispatch_contract(torch.fx.GraphModule(state,graph))

    def test_tensor_getitem_and_unknown_instructions_are_not_eager_fallback(self):
        plan=dict(schema='coarse-dispatch.v1',input_count=1,instructions=[dict(op='placeholder',name='x',index=0),dict(op='getitem',name='slice',container={'ref':'x'},index=0)])
        with self.assertRaisesRegex(ValueError,'cannot index a Tensor'):
            execute_dispatch(plan,(torch.zeros(4),),{})
        plan['instructions'][1]['op']='aten.add'
        with self.assertRaisesRegex(ValueError,'Unknown dispatch operation'):
            execute_dispatch(plan,(torch.zeros(4),),{})

if __name__=='__main__':unittest.main()
