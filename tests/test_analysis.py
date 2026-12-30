"""Test aggregate results on synthetic examples, without private inputs."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from analyze import KEYS, _summarize, load_scores, main


class AnalysisTests(unittest.TestCase):
    def test_demo_json(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "demo.json"
            main(["--demo", "--output", str(output)])
            example = json.loads(output.read_text(encoding="utf-8"))
        self.assertTrue(example["diagnostics"]["joint_rescue"])
        self.assertEqual(example["exchange"]["order_effect"], 1.0)

    def test_contrasts_use_complete_people(self):
        # In both repeats, only person 0 gains from E and only in its
        # original order. All other trials are correct under every arm.
        r = np.array([[0, 2, -3], [0, 1, -1], [0, -1, 1]], float)
        e = r.copy()
        e[0] = [0, -3, 2]
        scores = {key: np.tile(e if key == "E" else r, (2, 1)) for key in KEYS}
        d = _summarize(scores)
        self.assertEqual(d["rgb"]["errors"], 2)
        self.assertEqual(d["table_iii"]["E"]["net"], 2)
        self.assertEqual(d["table_iv"]["V"]["shared_rival"], 2)
        self.assertEqual(d["joint_errors"]["measured_only"], 2)
        self.assertEqual(d["joint_errors"]["simulated_order"], 0)
        self.assertEqual(d["uniform_reference"]["E"]["uniform_expected_hits"], 5.0)
        self.assertAlmostEqual(d["E_minus_V"]["order_effect"]["pp"], 100 / 3)
        self.assertEqual(d["E_minus_V"]["value_effect"]["pp"], 0.0)
        self.assertEqual(d["E_minus_V"]["gap"]["ci95_pp"], [0., 100.])
        json.dumps(d, allow_nan=False)

    def test_bad_score_archive(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.npz"
            np.savez(path, R=np.zeros(4))
            with self.assertRaisesRegex(ValueError, "expected exactly"):
                load_scores(path)
            np.savez(path, **{key: np.zeros(4) for key in KEYS})
            with self.assertRaisesRegex(ValueError, "shape"):
                load_scores(path)


if __name__ == "__main__":
    unittest.main()
