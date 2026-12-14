"""Recompute the reported metrics from task counts without model dependencies."""
import json
from pathlib import Path
import statistics
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ResultTests(unittest.TestCase):
    def test_released_scores(self):
        readme = (ROOT / "README.md").read_text()
        for size, step in (("2b", 3201), ("4b", 3151), ("9b", 3151)):
            with self.subTest(model=size):
                ovo = json.loads((ROOT / "results/ovo_bench" / f"{size}.json").read_text())["learned"]
                sb = json.loads((ROOT / "results/streamingbench" / f"{size}.json").read_text())
                self.assertTrue(ovo["complete"] and sb["complete"])
                counts = ovo["counts"]
                real = ("OCR", "ACR", "ATR", "STU", "FPD", "OJR")
                forward = ("REC", "SSR", "CRR")
                self.assertEqual(sum(counts[t]["total"] for t in real), 837)
                self.assertEqual(sum(counts[t]["episodes"] for t in forward), 172)

                def mean(tasks):
                    return statistics.mean(100 * counts[t]["correct"] / counts[t]["total"] for t in tasks)

                rt, fw = mean(real), mean(forward)
                self.assertAlmostEqual(ovo["realtime_avg"], rt)
                self.assertAlmostEqual(ovo["forward_avg"], fw)
                self.assertEqual(len(sb["tasks"]), 10)
                for key in ("correct", "total", "no_answer"):
                    self.assertEqual(sb["all"][key], sum(t[key] for t in sb["tasks"].values()))
                self.assertEqual(sb["all"]["total"], 2500)
                correct = sb["all"]["correct"]
                acc = 100 * correct / 2500
                self.assertEqual(acc, sb["all"]["accuracy"])
                row = (f"| StreamODA-{size.upper()} | {step} | {rt:.2f} | {fw:.2f} | "
                       f"{(rt + fw) / 2:.2f} | {acc:.2f} | {correct}/2500 |")
                self.assertIn(row, readme)


if __name__ == "__main__":
    unittest.main()
