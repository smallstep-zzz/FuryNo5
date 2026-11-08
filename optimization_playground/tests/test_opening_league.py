"""Decision/ABI guards are CPU-testable; hardware evidence comes from live reports."""
import copy
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch,Mock
from tplmachine.io import InputError
from optimization_playground.live_opening_league import compatible,plan_beam,choose_winner,bracket_upper,MlpNpuBackend
from optimization_playground.tests.test_egraph import contract
from optimization_playground.tests.test_experiment import fixture
from optimization_playground.methods import opening_league,learned,nearest


class OpeningLeague(unittest.TestCase):
    def test_portfolio_deduplicates_across_experts_and_shares_repeated_gene(self):
        result=plan_beam({'structural':['base','packed','split'],
                          'learned':['base','split','packed']},blocks=2,width=3)
        self.assertEqual([p for _,p in result],[('base','base'),('split','split'),('packed','packed')])
        self.assertEqual(len({p for _,p in result}),3)
        self.assertEqual(plan_beam({},width=3),[])
        for blocks,width in ((0,3),(9,3),(2,0)):
            with self.assertRaises(InputError):plan_beam({},blocks,width)

    def test_regression_or_empty_search_preserves_unchanged_plan(self):
        baseline=('base','base');faster=('packed','packed')
        self.assertEqual(choose_winner(baseline,{}),baseline)
        self.assertEqual(choose_winner(baseline,{faster:[1.1,1.2]}),baseline)
        self.assertEqual(choose_winner(baseline,{faster:[.8,.9]}),faster)
        self.assertEqual(choose_winner(baseline,{faster:[1,1]}),baseline)

    def test_contract_and_weights_cannot_be_mixed_or_unknown_family_claimed(self):
        meta={'workload':{'contract':contract(),'fixture_sha256':'fixed','model':'fixture'}}
        compatible([meta,copy.deepcopy(meta)])
        for key,value in (('fixture_sha256','changed'),('model','other')):
            other=copy.deepcopy(meta);other['workload'][key]=value
            with self.assertRaises(InputError):compatible([meta,other])
        for key,value in (('family','attention'),('state','stateful')):
            other=copy.deepcopy(meta);other['workload']['contract'][key]=value
            with self.assertRaises(InputError):compatible([other])
        other=copy.deepcopy(meta);other['workload']['contract']['inputs'][0]['dtype']='float32'
        with self.assertRaises(InputError):compatible([other])
        with self.assertRaises(InputError):compatible([])

    def test_missing_trace_retries_but_numerical_and_cpu_failures_do_not(self):
        for statuses,passed,calls,accepted in ((['unknown','npu_trace_observed'],True,2,True),
                (['unknown']*3,True,3,False),(['npu_trace_observed'],False,1,False),
                (['cpu_model_route_observed'],True,1,False)):
            runtime=type('Runtime',(),{})()
            runtime.profile_call=Mock(
                side_effect=[('output',{'status':s,'links':[]}) for s in statuses])
            backend=MlpNpuBackend.__new__(MlpNpuBackend)
            backend.instances={'candidate':(runtime,())};backend.input='input'
            backend.reference='reference';backend.contract={'precision':{}}
            with tempfile.TemporaryDirectory() as d, patch('tplmachine.research.l2_rules.compare',return_value={'passed':passed}):
                if accepted:self.assertEqual(backend.audit(('candidate',),Path(d)/'trace')['attempt'],1)
                else:
                    with self.assertRaises(InputError):backend.audit(('candidate',),Path(d)/'trace')
                self.assertEqual(runtime.profile_call.call_count,calls)

    def test_completed_background_does_not_wait_forever_for_an_active_wave(self):
        from optimization_playground.runtime import owned_window
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'result.json').write_text('{"status":"completed"}')
            with owned_window(root,root/'absent-state.json') as receipt:
                self.assertFalse(receipt['paused'])

    def test_host_wrapper_speedup_alone_cannot_promote_new_tcl(self):
        from optimization_playground.validate_tcl_portfolio import adoption
        case={'upper_ratio_heuristic':.8,'previous_upper_ratio':.8,'raw_control_upper_ratio':1.01}
        self.assertFalse(adoption([case]))
        case['raw_control_upper_ratio']=.8;self.assertTrue(adoption([case]))
        case['previous_upper_ratio']=None;self.assertFalse(adoption([case]))
        self.assertFalse(adoption([]))

    def test_screen_needs_fresh_repetitions(self):
        self.assertEqual(bracket_upper([.5]*7),float('inf'))
        self.assertAlmostEqual(bracket_upper([1]*30),1)
        self.assertLess(bracket_upper([.8,.81]*15),.95)

    def test_offline_portfolio_never_receives_targets(self):
        rows=fixture();model={'learned':learned.fit(rows),'nearest':nearest.fit(rows)}
        visible=[{k:v for k,v in r.items() if k!='target'} for r in rows[:8]]
        result=opening_league.rank(visible,model,3)
        self.assertEqual(len(set(result)),3)
        self.assertTrue(set(result)<={r['candidate'] for r in visible})


if __name__=='__main__':unittest.main()
