"""CPU tests of the named-entry decoder. No Furiosa SDK or NPU is used."""
import unittest
from contextlib import contextmanager

import torch

from fxbx_decode import GreedyDecoder


class FakeExecutionSession:
    """Use actual CPU tensors and isolate mutable history exactly per loan."""
    def __init__(self):
        self.calls = []
        self.active = set()
        self.nonfinite = False
        self.plan = {
            "source_metadata": {"greedy_decode": {
                "schema": "fury.example.greedy.v1", "max_context": 8, "vocab_size": 8}},
            "tensors": {"state:history": {"kind": "state"}}, "entries": {},
        }
        for name, width in (("prefill", 2), ("decode", 1)):
            names = [f"{name}:{role}" for role in ("tokens", "positions", "scores")]
            self.plan["entries"][name] = {
                "inputs": names[:2], "outputs": names[2:], "state_updates": {"state:history": f"{name}:new"}
            }
            for key in names[:2]:
                self.plan["tensors"][key] = {"kind": "user_input", "shape": [1, width],
                                             "stride": [width, 1], "dtype": "int32"}
            self.plan["tensors"][names[2]] = {"shape": [1, 8], "kind": "intermediate", "dtype": "float32"}

    @contextmanager
    def new_state(self):
        history = []
        self.active.add(id(history))
        try:
            yield history
        finally:
            self.active.remove(id(history))

    def run(self, entry, inputs, *, state, output_device):
        assert id(state) in self.active and output_device == "cpu"
        tokens, positions = inputs
        assert tokens.dtype == positions.dtype == torch.int32
        assert positions.tolist() == [list(range(len(state), len(state) + tokens.numel()))]
        self.calls.append((entry, positions.tolist()))
        state.extend(tokens[0].tolist())
        logits = torch.zeros(1, 8)
        logits[0, sum(state) % 8] = float("nan") if self.nonfinite else 1
        return (logits,)


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeExecutionSession()
        self.decoder = GreedyDecoder(self.model)

    def test_independent_prefill_and_incremental_positions(self):
        with self.decoder.request([1, 3], max_new_tokens=3) as a:
            self.assertEqual(next(a), 4)
            with self.decoder.request([2, 5], max_new_tokens=2) as b:
                self.assertEqual(next(b), 7)
                self.assertEqual(next(a), 0)
                self.assertEqual(next(b), 6)
            self.assertEqual(list(a), [0])
        self.assertEqual(self.model.active, set())
        self.assertEqual(self.model.calls[-1], ("decode", [[3]]))

    def test_abort_closes_iterator_and_releases_state(self):
        with self.decoder.request([1, 2], max_new_tokens=4) as tokens:
            self.assertEqual(next(tokens), 3)
        self.assertEqual(list(tokens), [])
        self.assertEqual(self.model.active, set())
        self.assertEqual(len(self.model.calls), 1)

    def test_eos_and_failure(self):
        with self.decoder.request([0, 1], max_new_tokens=3, eos_ids=[1]) as tokens:
            self.assertEqual(list(tokens), [1])
        self.assertEqual(len(self.model.calls), 1)
        self.model.nonfinite = True
        with self.assertRaisesRegex(ValueError, "non-finite"):
            with self.decoder.request([0, 1], max_new_tokens=3) as tokens:
                list(tokens)
        self.assertFalse(self.model.active)

    def test_bad_input_rejected_before_new_state(self):
        for prompt, count in (([1], 2), ([1, 2], 7), ([1, 8], 1)):
            with self.assertRaises(ValueError):
                with self.decoder.request(prompt, max_new_tokens=count):
                    self.fail("invalid input accepted")
        self.assertFalse(self.model.calls)
        self.assertFalse(self.model.active)

    def test_contract_rejects_missing_updates(self):
        self.model.plan["entries"]["decode"]["state_updates"].clear()
        with self.assertRaisesRegex(ValueError, "update every state"):
            GreedyDecoder(self.model)


if __name__ == "__main__":
    unittest.main()
