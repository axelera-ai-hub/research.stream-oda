"""CPU checks for the two benchmarks' decoding policies."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in (
    "algorithm/inference", "evaluation/ovo_bench", "evaluation/streamingbench",
)]
from ovo_adapter import EvalStreamODA, SENSE_HI, SENSE_LO, START
from final_adapter import StreamingBenchModel


class DeadlineTests(unittest.TestCase):
    def setUp(self):
        self.model = object.__new__(StreamingBenchModel)
        self.model.ids = {SENSE_HI: 0, SENSE_LO: 1, "space": 2, START: 3}
        self.model.stop_ids = [4, 5]
        self.scores = torch.arange(8, dtype=torch.float).unsqueeze(0)

    def decode(self, rules, step):
        tokens = torch.zeros((1, 10 + step), dtype=torch.long)
        return rules(tokens, self.scores.clone())

    def test_deadline(self):
        rules = self.model._stream_rules(10, None, START)
        for step, allowed in enumerate(([0, 1], [2], [3], [0, 1, 2, 3, 6, 7], list(range(8)))):
            logits = self.decode(rules, step)
            self.assertEqual(torch.isfinite(logits[0]).nonzero().flatten().tolist(), allowed)
            if step in (0, 3, 4):
                self.assertTrue(torch.equal(logits[0, allowed], self.scores[0, allowed]))

    def test_other_turns_allow_silence(self):
        normal = self.model._stream_rules(10, None, None)
        for step in (2, 3, 4):
            self.assertTrue(torch.equal(self.decode(normal, step), self.scores))

    def test_ovo_rejects_forced_answers(self):
        with self.assertRaises(NotImplementedError):
            EvalStreamODA._stream_rules(self.model, 10, None, START)


if __name__ == "__main__":
    unittest.main()
