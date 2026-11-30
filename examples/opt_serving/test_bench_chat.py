import argparse
from pathlib import Path
import unittest

from bench_chat import compare, record


class ProtocolTest(unittest.TestCase):
    def test_common_contract(self):
        args = argparse.Namespace(workload=Path(__file__).with_name("workload.json"),
                                  repeats=2, max_tokens=12, concurrency=1, model="demo",
                                  endpoint="unused", label="A", comparison_id="profile", timeout=30)
        calls = []

        def fake(url, payload, timeout):
            self.assertIs(payload["stream"], False)
            calls.append(payload)
            return {"choices": [{"message": {"content": "ok"}}]}

        left = record(args, fake)
        self.assertEqual(len(calls), 9)
        self.assertEqual(len(left["requests"]), 6)
        self.assertIsNone(left["completion_tokens_per_s"])
        self.assertEqual(compare(left, left)["identical_visible_answers"], 6)
        with self.assertRaises(ValueError):
            compare(left, dict(left, protocol={}))
