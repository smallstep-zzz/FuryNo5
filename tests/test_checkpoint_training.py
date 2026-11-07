import unittest
from tplmachine.research.checkpoint_training import failure_key, partition


class CheckpointTests(unittest.TestCase):
    def test_duplicate_causes_ignore_pid_path_and_shape(self):
        self.assertEqual(failure_key({'message': 'pid 13 /a aten::addmm import failed'}),
                         failure_key({'message': 'pid 92 /b aten::addmm import failed'}))
        self.assertNotEqual(failure_key({'message': 'NPU numerical oracle failed'}),
                            failure_key({'message': 'NPU execution trace incomplete'}))

    def test_canonical_and_old_training_leakage_removed_before_binding(self):
        def row(q, group, split, binding='b'):
            return dict(query_id=q, leakage_group=group, split=split, input_binding_sha256=binding)
        rows=[row('seen','train','train'),row('seen','v0','validation','other'),
              row('old','v1','validation'),row('group-overlap','oldgroup','validation'),
              row('q2','v2','validation'),row('q3','v3','validation')]
        train, select, holdout=partition(rows,[row('old','oldgroup','train')])
        self.assertEqual({r['canonical_query_id'] for r in select+holdout}, {'q2','q3'})
        self.assertFalse({r['leakage_group'] for r in select}&{r['leakage_group'] for r in holdout})
        self.assertNotEqual(train[0]['query_id'],train[0]['canonical_query_id'])


if __name__ == '__main__':
    unittest.main()
