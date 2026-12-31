import platform
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from inverse_design.audit import network_score, score_track, verify
from inverse_design.data import load_json, save_json
from inverse_design.experiment import execute
from inverse_design.networks import loads, optimize_network
from inverse_design.physics import unit_cost
from inverse_design.report import render


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.strict = sys.platform == "linux" and platform.machine() in (
            "x86_64",
            "aarch64",
        )
        execute(cls.root, seed=31415, quick=True, portable=not cls.strict)
        cls.result = verify(cls.root)

    def test_full_protocol(self):
        cfg = load_json(self.root / "protocol.json")
        if self.strict:
            self.assertTrue(all("denial verified" in s for s in cfg["isolation"]))
        self.assertTrue(self.result["passed"], self.result["tests"])
        self.assertEqual(self.result["networks"], 784)
        self.assertAlmostEqual(self.result["exponent"], 3.0, places=5)
        self.assertIsNone(self.result["shuffled_exponent"])
        self.assertEqual(len(self.result["challenges"]), 10)
        for row in self.result["challenges"]:
            self.assertAlmostEqual(row["observed"], row["forecast"], places=5)
            self.assertAlmostEqual(
                row["stats"]["fixture_power"], row["forecast"], places=5
            )
        direct = self.result["challenges"][0]
        self.assertEqual(direct["n"], 2)
        self.assertEqual(direct["stats"]["branched"], 0)
        self.assertIsNone(direct["stats"]["free_power"])
        self.assertLess(direct["stats"]["max_gap_bound"], 1e-12)
        self.assertLess(self.result["unseen"]["median_gap_bound"], 0.001)
        self.assertEqual(len(self.result["tracks"]), 6)
        self.assertLess(max(t["relative_gap"] for t in self.result["tracks"]), 0.001)

    def test_geometry_with_new_start(self):
        with np.load(self.root / "data" / "training.npz") as source:
            data = dict(source)
        q = loads(data["demand"])

        def oracle(r):
            return unit_cost(r, q, data["viscosity"], data["price"], 4)

        other = optimize_network(oracle, data["sites"], data["demand"], seed=71)
        np.testing.assert_allclose(other["cost"], data["cost"], rtol=1e-3, atol=0)

    def test_detect_corrupt_cost(self):
        with np.load(self.root / "data" / "unseen.npz") as source:
            data = dict(source)
        data["cost"][0] *= 0.5
        with self.assertRaisesRegex(ValueError, "cost"):
            network_score(data, 4, 3, len(data["cost"]))

    def test_detect_corrupt_track(self):
        data = load_json(self.root / "data" / "tracks.json")[0]
        data["elapsed"][20] += 1
        with self.assertRaisesRegex(ValueError, "Transit time mismatch"):
            score_track(data, self.result["path"]["terms"])

    def test_report_and_replay(self):
        save_json(self.root / "summary.json", self.result)
        render(self.root)
        html = (self.root / "report.html").read_text()
        self.assertNotIn("__EXPERIMENT__", html)
        self.assertNotIn("https://", html)
        self.assertEqual(verify(self.root), self.result)

    def test_prevent_overwrite(self):
        with self.assertRaises(FileExistsError):
            execute(self.root, quick=True)
