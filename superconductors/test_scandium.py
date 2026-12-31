"""Regression checks for the ambient formula and static-energy screens."""

import csv
import json
import unittest

from ase.formula import Formula

from .ambient_audit import additional_formulas, audit, explain_sc_yb, key
from .frontier import pareto
from .scandium import CASES, TARGETS, trial
from .scandium_results import (
    FORMULA,
    OUT,
    check_report,
    evaluate,
    model_estimate,
    score,
)


class AmbientScreen(unittest.TestCase):
    def test_formula_is_scandium_and_ytterbium(self):
        for name in TARGETS:
            cell = trial(name)
            self.assertEqual(cell.symbols.formula.count(), FORMULA)
            self.assertEqual(len(cell), 20)
        self.assertEqual(trial("SrAu2").symbols.formula.count(), {"Sr": 2, "Au": 4})
        for metal in ("Sr", "Yb"):
            self.assertEqual(
                trial(metal + "H2-Pnma").symbols.formula.count(), {metal: 4, "H": 8}
            )

    def test_cell_multiplicities_and_mev_per_atom(self):
        energies = dict.fromkeys(CASES, 0.0)
        energies.update(
            {
                "ScH2": -1.0,
                "YbH2": -0.5,
                "YbH2-Pnma": -4.0,
                "SrH2-Pnma": -4.0,
                "SrAu2": -6.0,
                "SrAuH3": -1.0,
                "SrAuH3-input": -100.0,
                "hex": -3.0,
            }
        )
        rows = score(energies)
        self.assertEqual(rows["hex"]["restricted_hull_gap_meV_atom"], 0.0)
        self.assertAlmostEqual(rows["cubic"]["restricted_hull_gap_meV_atom"], 100)
        self.assertAlmostEqual(rows["cubic"]["weights"]["YbH2-Pnma"], 0.25)
        self.assertAlmostEqual(rows["cubic"]["weights"]["H2"], 7)
        self.assertAlmostEqual(rows["SrAuH3"]["weights"]["SrAu2"], 0.25)
        self.assertAlmostEqual(rows["SrAuH3"]["weights"]["SrH2-Pnma"], 0.125)
        self.assertAlmostEqual(rows["SrAuH3"]["excess_meV_atom"], 200)

    def test_pressure_extrapolation(self):
        row = model_estimate()
        self.assertEqual(row["nearest_formula"], "ScYbH12")
        self.assertEqual(row["nearest_GPa"], 70)
        result = explain_sc_yb()
        self.assertAlmostEqual(result["predicted_K"], 189.2253, places=4)
        self.assertAlmostEqual(result["without_Sc_Yb_H_K"], 103.6343, places=4)
        self.assertGreater(result["at_least_50_GPa_weight"], 0.95)
        self.assertLess(result["zero_GPa_weight"], 0.003)
        zero = audit(0)
        self.assertFalse(zero["ScYbH18_has_family_at_pressure"])
        self.assertEqual(zero["matching_elements_and_pressure"], 246)
        self.assertEqual(zero["also_pass_distance"], 192)

    def test_new_formulas_are_unique_and_match_the_archive(self):
        pool = additional_formulas()
        with (OUT / "formulas.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(pool))
        self.assertEqual({r["formula"] for r in rows}, set(pool.values()))
        self.assertTrue(all(key(Formula(f).count()) == k for k, f in pool.items()))
        summary = json.loads((OUT / "pressure_audit.json").read_text())["HTSC_2025"]
        self.assertEqual(
            sum(bool(r["HTSC_2025_entry"]) for r in rows), summary["additional_overlap"]
        )
        self.assertIn("SrAuH3", pool.values())
        self.assertNotIn("Mg2IrH6", pool.values())

    def test_decomposition_from_archived_logs(self):
        data = evaluate()
        check_report(data, json.loads((OUT / "analysis.json").read_text()))
        for stage in ("1", "2"):
            comp = data["stages"][stage]["comparison"]
            for n in TARGETS:
                self.assertGreater(comp[n]["restricted_hull_gap_meV_atom"], 500)
                self.assertAlmostEqual(comp[n]["weights"]["YbH2-Pnma"], 0.25)
                self.assertLess(comp[n]["enumeration_error_eV"], 1e-7)
            self.assertGreater(
                comp["SrAuH3"]["excess_meV_atom"],
                comp["SrAuH3"]["selected_reactions_meV_atom"]["orthorhombic"],
            )

    def test_published_frontier_uses_lower_hull_distance(self):
        data = json.loads((OUT / "published_frontier.json").read_text())
        cases = data["frontier"]
        dominated = {"formula": "test", "K": 50, "hull_meV_atom": 56}
        self.assertEqual(pareto([dominated] + cases, cost="hull_meV_atom"), cases)
        self.assertEqual(cases[0]["formula"], "Mg2RhH6")
        self.assertEqual(cases[-1]["formula"], "PtH4")
