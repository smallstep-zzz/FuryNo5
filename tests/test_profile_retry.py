import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from tplmachine.research.backend import profile_graph, precision_options
from tplmachine.research.rules import SchedulePlan


class ProfileRetryTests(unittest.TestCase):
    def test_declared_fp32_and_decomposition_cannot_be_implicitly_downcast(self):
        for dtype, plan, strict in [('float32',SchedulePlan(),True),
                                     ('bfloat16',SchedulePlan(decomposition=True),True),
                                     ('bfloat16',SchedulePlan(),False)]:
            options=precision_options({'inputs':[{'dtype':dtype}]},plan,'public_aten')
            self.assertEqual(options,{'implicit_type_casting':False,'implicit_type_casting_all_activation':False} if strict else {})

    def run_trace(self, traces):
        with tempfile.TemporaryDirectory() as tmp:
            used=[]
            @contextlib.contextmanager
            def profiler(path):
                index=len(used);used.append(path)
                yield
                Path(path).write_text(json.dumps({'traceEvents':traces[min(index,len(traces)-1)]}))
            actual, events, cov=profile_graph(lambda: 7,tmp,profiler)
            return len(used),actual,events,cov

    def test_transient_empty_trace_retries_outside_measurement(self):
        n,actual,_,cov=self.run_trace([[],[{'name':'npu::Task','args':{'uid':0}}]])
        self.assertEqual((n,actual,cov['unknown_graphs']),(2,7,0))

    def test_persistent_missing_trace_stays_unknown(self):
        n,_,_,cov=self.run_trace([[]])
        self.assertEqual((n,cov['unknown_graphs']),(3,1))

    def test_cpu_route_never_hidden_by_retry(self):
        n,_,events,cov=self.run_trace([[{'name':'run_by_cpu'}],[{'name':'npu::Task','args':{'uid':0}}]])
        self.assertEqual(n,1)
        self.assertEqual(events[0]['name'],'run_by_cpu')
        self.assertEqual(cov['unknown_graphs'],1)


if __name__=='__main__':unittest.main()
