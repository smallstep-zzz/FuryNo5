import unittest
from optimization_playground.boundary_fusion import choose


def scores(**updates):
    values={k:[1.0]*30 for k in ('torch_joint/split_deferred','tcl_joint/split_deferred','tcl_joint/torch_joint','split_deferred/split_sync')}
    values.update({k:[v]*30 for k,v in updates.items()});return values


class BoundaryFusion(unittest.TestCase):
    def test_keep_original_when_no_robust_gain(self):
        self.assertEqual(choose(scores()),'split_sync')
    def test_prefer_official_whole_torch_when_tcl_is_indistinguishable(self):
        self.assertEqual(choose(scores(**{'torch_joint/split_deferred':.6,'tcl_joint/split_deferred':.6})), 'torch_joint')
    def test_tcl_must_beat_whole_torch_not_only_split(self):
        self.assertEqual(choose(scores(**{'torch_joint/split_deferred':.6,'tcl_joint/split_deferred':.5,'tcl_joint/torch_joint':.8})), 'tcl_joint')
    def test_deferred_sync_is_an_independent_candidate(self):
        self.assertEqual(choose(scores(**{'split_deferred/split_sync':.8})), 'split_deferred')
    def test_too_few_samples_cannot_promote(self):
        self.assertEqual(choose({k:v[:3] for k,v in scores(**{'torch_joint/split_deferred':.5}).items()}),'split_sync')

if __name__=='__main__':unittest.main()

try:
 import torch
except ImportError:
 torch=None

@unittest.skipIf(torch is None,'torch needed for numerical-fixture guard')
class SignalQuality(unittest.TestCase):
 def test_zero_output_cannot_pass_nonzero_reference(self):
  from optimization_playground.boundary_fusion import signal_check
  self.assertFalse(signal_check(torch.zeros(128),torch.ones(128))['passed'])
 def test_tiny_fixture_does_not_hide_errors_in_absolute_tolerance(self):
  from optimization_playground.boundary_fusion import signal_check
  from tplmachine.io import InputError
  with self.assertRaises(InputError):signal_check(torch.zeros(128),torch.ones(128)*1e-9)
 def test_unchanged_signal_passes(self):
  from optimization_playground.boundary_fusion import signal_check
  x=torch.randn(128)
  self.assertTrue(signal_check(x,x)['passed'])
