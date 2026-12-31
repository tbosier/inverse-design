"""Pressure must be minimized only over candidates with adequate evidence."""

import unittest

from .frontier import Evidence, aggregate, cap_table, pareto


class FrontierTests(unittest.TestCase):
    def test_caps_ties_and_repeated_values(self):
        rows = [
            {"formula": f, "GPa": p, "K": k, "row": str(i)}
            for i, (f, p, k) in enumerate(
                [
                    ("A", 0, 50),
                    ("A", 0, 250),
                    ("A", 0, 50),
                    ("B", 2, 220),
                    ("C", 2, 225),
                    ("D", 2, 225),
                    ("E", 3, 225),
                    ("F", 40, 300),
                ]
            )
        ]
        values = aggregate(rows)
        self.assertEqual(values[0]["K"], 150)
        self.assertEqual([r["formula"] for r in pareto(values)], ["A", "C", "D", "F"])
        self.assertEqual(cap_table(values)[2]["K"], 225)

    def test_gates_and_strict_boundary(self):
        record = {
            "formula": "Test",
            "phase": "one",
            "source": "synthetic",
            "GPa": 20,
            "screen_K": 340,
            "metal": True,
            "hull_consistent": True,
            "phonons_clear": True,
            "nuclear_effects_checked": True,
            "epc": 2,
            "wlog_K": 1200,
            "sensitivity_low_K": 301,
        }
        self.assertTrue(Evidence(**record).assess()["qualifies"])
        for key, value in [
            ("sensitivity_low_K", 300),
            ("hull_consistent", None),
            ("wlog_K", 0),
            ("phonons_clear", False),
            ("epc", None),
            ("nuclear_effects_checked", False),
        ]:
            with self.subTest(key=key):
                self.assertFalse(
                    Evidence(**{**record, key: value}).assess()["qualifies"]
                )


if __name__ == "__main__":
    unittest.main()
