"""Large native traces must stay usable by the model inspector."""
from time import perf_counter
import unittest
from tplmachine.inspector.worker import trace_summary


class TraceScalingTests(unittest.TestCase):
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
