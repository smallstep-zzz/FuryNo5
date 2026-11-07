import unittest
from tplmachine.evidence import candidate_rejection


class CandidateRecoveryTests(unittest.TestCase):
    def test_known_local_failures_continue_without_training(self):
        for status, reasons in [('unstable', ['non_training_measurement_status']),
                                ('measured', ['correctness_or_completion']),
                                ('measured', ['coverage', 'unknown_graphs'])]:
            with self.subTest(status=status, reasons=reasons):
                self.assertTrue(candidate_rejection({'status': status},
                    {'accepted': False, 'reasons': reasons}))

    def test_integrity_environment_unknown_and_accepted_do_not_skip(self):
        for reasons in [['proof_hash'], ['environment_mismatch'],
                        ['samples', 'proof_hash'], ['new_unknown_failure'], []]:
            with self.subTest(reasons=reasons):
                self.assertFalse(candidate_rejection({'status': 'measured'},
                    {'accepted': False, 'reasons': reasons}))
        self.assertFalse(candidate_rejection({'status': 'measured'},
            {'accepted': True, 'reasons': []}))


if __name__ == '__main__':
    unittest.main()
