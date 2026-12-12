"""Run: python -m unittest tests/test_constant_preflight.py  (needs torch)"""
import unittest

import torch
import torch.nn as nn

from furyno5.constant_preflight import ConstantPreflightError, check_constants, constant_findings


class WithTable(nn.Module):
    """A fixed table stored as a plain tensor attribute: torch.export embeds it as a constant."""
    def __init__(self, table):
        super().__init__()
        self.table = table

    def forward(self, x):
        return x * self.table


def export(module, x):
    return torch.export.export(module.eval(), (x,), strict=False)


class ConstantPreflightTest(unittest.TestCase):
    def test_small_real_constant_passes(self):
        ep = export(WithTable(torch.ones(4, 8)), torch.ones(4, 8))
        self.assertEqual(constant_findings(ep), [])
        self.assertIs(check_constants(ep), ep)

    def test_complex_constant_is_classified(self):
        table = torch.polar(torch.ones(4, 8), torch.zeros(4, 8))
        ep = export(WithTable(table), torch.ones(4, 8, dtype=torch.complex64))
        codes = [f['code'] for f in constant_findings(ep)]
        self.assertEqual(codes, ['complex_constant'])
        with self.assertRaises(ConstantPreflightError):
            check_constants(ep)

    def test_constant_over_replay_cap_is_classified(self):
        table = torch.ones(1024, 1024)  # 4 MiB in float32
        ep = export(WithTable(table), torch.ones(1024, 1024))
        findings = constant_findings(ep)
        self.assertEqual([f['code'] for f in findings], ['constant_over_replay_cap'])
        self.assertEqual(findings[0]['bytes'], 4 * 1024 * 1024)


if __name__ == '__main__':
    unittest.main()
