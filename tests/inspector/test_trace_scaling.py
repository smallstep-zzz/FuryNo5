"""Large native traces must stay usable by the model inspector."""
from time import perf_counter
import unittest
from tplmachine.inspector.worker import trace_summary, omit_empty_step_metrics


class TraceScalingTests(unittest.TestCase):
    def test_empty_rows_compact_without_losing_zero_measurements_or_coverage(self):
        value={'coverage':{'status':'not_established','confirmed_compute_steps':1,'expected_compute_steps':3},
               'steps':[{'step':'0','npu_task_events':1,'device_union_us':0,'profiled_host_us':None},
                        {'step':'1','npu_task_events':0,'device_union_us':None,'profiled_host_us':0},
                        {'step':'2','npu_task_events':0,'device_union_us':None,'profiled_host_us':None}]}
        before=dict(value['coverage'])
        omit_empty_step_metrics(value)
        self.assertEqual([row['step'] for row in value['steps']],['0','1'])
        self.assertEqual(value['unattributed_steps'],1)
        self.assertEqual(value['coverage'],before)

    def test_large_plan_keeps_all_correlations_without_quadratic_work(self):
        count=20000
        events=[{'name':f'npu::Task::execution_plan::forward::{i}::same-kernel',
                 'ph':'X','ts':i*2,'dur':1} for i in range(count)]
        steps=[{'kernel':'same-kernel'} for _ in range(count)]
        start=perf_counter()
        result=trace_summary(events,steps)
        self.assertEqual(result['npu_task_events'],count)
        self.assertTrue(all(row['npu_task_events']==1 and row['device_union_us']==1 for row in result['steps']))
        self.assertLess(perf_counter()-start,5,'Large plan correlation should complete within seconds')
