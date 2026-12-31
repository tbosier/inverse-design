"""Independent energy and material balance tests."""

import unittest

from .hull import phase_lp
from .zero_results import check_balance


class PhaseCompetition(unittest.TestCase):
    def test_two_pressure_release_reactions(self):
        for case in ("CaNa34", "CaMg32"):
            check_balance(case)

    def test_selects_lower_polymorph_per_atom_and_fractional_cells(self):
        # Same formula. One comparison cell contains two units of AB.
        refs = {
            "A": ({"A": 1}, 0),
            "B": ({"B": 1}, 0),
            "AB": ({"A": 1, "B": 1}, -1.2),
            "AB_double": ({"A": 2, "B": 2}, -3.0),
            "BC": ({"B": 1, "C": 1}, -20.0),
        }
        out = phase_lp({"A": 2, "B": 1}, -1.2, refs)
        self.assertEqual(out["weights"], {"A": 1.0, "AB_double": 0.5})
        self.assertEqual(out["balanced_vertices"], 3)
        self.assertAlmostEqual(out["restricted_hull_gap_meV_atom"], 100)
        self.assertNotIn("BC", out["eligible"])
        self.assertEqual(
            phase_lp({"A": 2, "B": 1}, -2.0, refs)["restricted_hull_gap_meV_atom"], 0
        )

    def test_infeasible(self):
        with self.assertRaises(ValueError):
            phase_lp({"A": 2, "B": 1}, -2, {"AB": ({"A": 1, "B": 1}, -1)})


if __name__ == "__main__":
    unittest.main()
