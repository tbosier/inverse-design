"""Fast checks of measurement definitions, data splits and crystal inputs."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np

from .bonding import estimate, networking, spans_all
from .cells import distances, prototype
from .collect import CASES, compositions, enthalpy, mixing
from .crosscheck import dataset
from .electronic import binary
from .search import design
from .survey import summarize

HERE = Path(__file__).resolve().parent


class PeriodicTopology(unittest.TestCase):
    def test_tiny_boundary_blob_is_not_a_network(self):
        mask = np.zeros((9, 9, 9), bool)
        mask[:3, :3, :3] = True
        self.assertFalse(spans_all(np.roll(mask, (-1, -1, -1), axis=(0, 1, 2))))
        mask[:, :, :] = False
        mask[:, :, 0] = True
        self.assertFalse(spans_all(mask))

    def test_three_axes_must_be_connected(self):
        mask = np.zeros((9, 9, 9), bool)
        mask[:, 0, 0] = True
        mask[2, :, 2] = True
        mask[4, 4, :] = True
        self.assertFalse(spans_all(mask))
        mask[0, :, 0] = True
        mask[0, 0, :] = True
        self.assertTrue(spans_all(mask))
        self.assertAlmostEqual(
            networking(np.where(mask, 0.645, 0.075)), 0.645, delta=0.00013
        )

    def test_threshold_not_affected_by_translation(self):
        grid = np.random.default_rng(10).uniform(size=(9, 8, 10))
        a = np.roll(grid, (3, -4, 8), axis=(0, 1, 2))
        for n in (1, 3):
            self.assertEqual(networking(a, n), networking(grid, n))
        self.assertLessEqual(networking(grid, 1), networking(grid, 3))
        self.assertAlmostEqual(estimate(0.6, 0.8, 0.125), 95.0)


class Chemistry(unittest.TestCase):
    def test_cell_compositions_and_distances(self):
        import re

        for tag in CASES:
            if tag in ("H3S", "LaH10"):
                a = binary(tag)
            else:
                m1, m2, h = re.fullmatch(
                    r"([A-Z][a-z]?)([A-Z][a-z]?)(\d+)", tag
                ).groups()
                a = prototype(int(h) // 2, m1, m2)
            self.assertEqual(a.symbols.formula.count(), compositions(tag))
            self.assertGreater(distances(a)[0], 0.94)
            if tag == "LaH10":
                self.assertGreater(distances(a)[0], 1.1)

    def test_energy_and_balance(self):
        self.assertAlmostEqual(enthalpy(-3, 10, 16.02176634), -2.0)
        rows = [
            {
                "case": case,
                "target_GPa": 350,
                "method": "same",
                "atoms": 38,
                "enthalpy_eV": e,
            }
            for case, e in zip(["CaMg32", "CaCa32", "MgMg32"], [-10.038, -12, -8])
        ]
        self.assertAlmostEqual(mixing(rows), -1)
        rows[1]["target_GPa"] = 300
        with self.assertRaises(ValueError):
            mixing(rows)
        rows[1].update(target_GPa=350, case="NaNa34")
        with self.assertRaises(ValueError):
            mixing(rows)

    def test_search_and_survey(self):
        with (HERE / "literature.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            summarize(rows), json.loads((HERE / "survey.json").read_text())
        )
        pairs = [row for h in (16, 17) for row in design(rows, h)]
        self.assertEqual(len(pairs), 20)
        self.assertEqual(
            [(r["A"], r["B"]) for r in pairs if r["engine_pick"]],
            [("Ca", "Mg"), ("Ca", "Na")],
        )

    def test_no_element_group_leakage(self):
        with (HERE / "literature.csv").open() as f:
            samples = dataset(csv.DictReader(f))
        with (HERE / "heldout.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(samples))
        folds = {}
        for r, s in zip(rows, samples):
            self.assertEqual(
                (r["formula"], float(r["GPa"]), r["group"], float(r["reported_K"])),
                (*s[:3], s[4]),
            )
            folds.setdefault(r["group"], set()).add(r["fold"])
        self.assertTrue(all(len(f) == 1 for f in folds.values()))
        self.assertEqual(len(folds), 262)


if __name__ == "__main__":
    unittest.main()
