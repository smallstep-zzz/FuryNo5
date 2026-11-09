import os
from pathlib import Path
import tempfile
import time
import unittest

from optimization_playground.fault_domains import FaultDomains, FaultScope, PersistentWorker, commit_verified


def candidate(payload):
    if payload.get('oom'):
        error=type('OutOfMemoryError',(RuntimeError,),{'__module__':'torch'})
        raise error('allocator pressure')
    if payload.get('crash'):
        os._exit(17)
    if payload.get('sleep'):
        time.sleep(10)
    if payload.get('unsupported'):
        raise NotImplementedError('this exact contract')
    return {'status': 'passed', 'verified': True, 'value': 3, 'pid': os.getpid(), 'cost_s': 0}


class FaultIsolation(unittest.TestCase):
    def test_crash_timeout_are_local_and_incumbent_survives(self):
        domains = FaultDomains(max_retries=0, failure_limit=1)
        incumbent = {'verified': True, 'candidate': 'baseline'}
        callback = __name__ + ':candidate'
        scope = FaultScope('env', 'source', 'shape-a', 'candidate-a', 'compile')
        crash = domains.run(scope, callback, {'crash': True}, incumbent=incumbent)
        self.assertEqual(crash['kind'], 'crash')
        self.assertEqual(crash['incumbent'], incumbent)
        self.assertTrue(domains.run(scope, callback, {'crash': True})['circuit_open'])
        timeout_scope = FaultScope('env', 'source', 'shape-a', 'candidate-timeout', 'compile')
        timeout = domains.run(timeout_scope, callback, {'sleep': True}, timeout_s=0.1, incumbent=incumbent)
        self.assertEqual(timeout['kind'], 'timeout')
        self.assertEqual(timeout['incumbent'], incumbent)
        oom=domains.run(FaultScope('env','source','shape','oom','gate'),callback,{'oom':True})
        self.assertEqual(oom['kind'],'resource')
        other = FaultScope('env', 'source', 'shape-b', 'candidate-a', 'compile')
        good = domains.run(other, callback, {})
        self.assertEqual(good['status'], 'passed')
        unsupported_scope = FaultScope('env', 'source', 'shape-b', 'candidate-unsupported', 'compile')
        unsupported = domains.run(unsupported_scope, callback, {'unsupported': True, 'remaining_s': 4})
        self.assertEqual(unsupported['kind'], 'unsupported')
        self.assertTrue(domains.run(unsupported_scope, callback, {'unsupported': True, 'remaining_s': 3})['cached'])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'evidence.json'
            self.assertEqual(commit_verified(path, good), commit_verified(path, good))
            with self.assertRaises(ValueError):
                commit_verified(path, dict(good, value=4))
            self.assertIn('"value":3', path.read_text())

    def test_persistent_pid_reused_then_crash_restarts_worker(self):
        callback = __name__ + ':candidate'
        scope = FaultScope('env', 'source', 'shape', 'good', 'compile')
        with PersistentWorker() as worker:
            domains = FaultDomains(max_retries=0, runner=worker)
            first = domains.run(scope, callback, {}, timeout_s=2)
            second = domains.run(scope, callback, {}, timeout_s=2)
            self.assertEqual(first['pid'], second['pid'])
            self.assertGreater(second['cost_s'], 0)
            oom_scope=FaultScope('env','source','shape','oom','gate')
            self.assertEqual(domains.run(oom_scope,callback,{'oom':True})['kind'],'resource')
            refreshed=domains.run(scope,callback,{},timeout_s=2)
            self.assertNotEqual(second['pid'],refreshed['pid'])
            crash_scope = FaultScope('env', 'source', 'shape', 'crash', 'compile')
            self.assertEqual(domains.run(crash_scope, callback, {'crash': True})['kind'], 'crash')
            after = domains.run(scope, callback, {}, timeout_s=2)
            self.assertEqual(after['status'], 'passed')
            self.assertNotEqual(first['pid'], after['pid'])


if __name__ == '__main__':
    unittest.main()
