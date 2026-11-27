import unittest

from tplmachine.inspector.profiling import device_profile


def task(start, duration, cluster=0, uid='one'):
    return dict(name='npu0::Task', ph='X', ts=start, dur=duration, tid=cluster,
                args=dict(device_index=0, chip_index=0, stream_id=0,
                          cluster_index=cluster, uid=uid))


class ProfileTests(unittest.TestCase):
    def test_parallel_clusters_are_not_double_counted(self):
        events = [task(100, 9000), task(102, 8998, 1), task(9200, 2700), task(9201, 2699, 1)]
        value = device_profile(events)
        self.assertEqual(value['device_busy_us'], 11700)
        self.assertEqual(value['task_windows_total'], 2)
        self.assertEqual(value['hotspots'][0]['device_us'], 9000)
        self.assertEqual(value['hotspots'][0]['lanes'], 2)
        self.assertEqual(value['operator_attribution'], 'unavailable')

    def test_execution_identity_and_transfers_stay_separate(self):
        events = [task(0, 10), task(0, 10, uid='two'),
                  dict(name='npu0::d2h', ph='X', ts=12, dur=3),
                  dict(name='npu0::profile_d2h', ph='X', ts=16, dur=100)]
        value = device_profile(events)
        self.assertEqual(value['task_windows_total'], 2)
        self.assertEqual(value['device_busy_us'], 10)
        self.assertEqual(value['transfers'], dict(h2d_us=None, d2h_us=3))

    def test_missing_identity_and_invalid_events_are_not_correlated(self):
        events = [dict(name='npu0::Task', ph='X', ts=0, dur=10)] * 2
        events += [task(0, float('nan')), task(0, -1), dict(name='npu0::Task', ph='B')]
        value = device_profile(events, limit=1)
        self.assertEqual(value['task_windows_total'], 2)
        self.assertEqual(len(value['hotspots']), 1)
        self.assertEqual(device_profile([])['device_busy_us'], 0)


if __name__ == '__main__':
    unittest.main()
