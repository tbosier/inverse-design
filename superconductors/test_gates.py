"""Exercise fast routing, scientific holds and the archived calculation logs."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import competition, gate_dft, gate_review, gates, metal_results
from .frontier import Evidence
from .gate_model import WAVENUMBER, optical
from .gate_sources import canonical
from .gates import OUT, Policy
from .scandium_results import check_report


def load(name):
    return json.loads((OUT / name).read_text())


class Screening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = gates.formulas()
        cls.index = load("index.json")
        cls.models = load("model.json")
        cls.replay = gates.screen(cls.names, cls.index, cls.models, Policy(), 8)

    def test_lookup_is_by_composition_then_phase(self):
        self.assertEqual(canonical("MgNiH3"), canonical("Ni2Mg2H6"))
        self.assertEqual(len({canonical(name) for name in self.names}), len(self.names))
        base = {"formula": "MgNiH3", "source": "MP", "atoms": 5}
        phases = {"x": base, "y": {**base, "hull_meV": 99}}
        result, rows, queue, waiting = gates.screen(
            ["MgNiH3", "NoMatch"], phases, {}, Policy(), 4
        )
        self.assertEqual(waiting, ["NoMatch"])
        self.assertEqual(result["level1"], {"screen": 1, "hull": 1})
        self.assertEqual(rows[0]["level2"], "unscored")
        self.assertEqual(queue, [])
        with self.assertRaises(ValueError):
            gates.level1({**base, "target_GPa": 50}, Policy())
        with self.assertRaises(ValueError):
            gates.level1({**base, "hull_meV": float("nan")}, Policy())
        with self.assertRaises(ValueError):
            gates.screen(["MgNiH3"], phases, {"z": {}}, Policy(), 1)

    def test_routing_boundaries_and_unknowns(self):
        p = Policy()
        r = {"source": "MP", "atoms": 10, "hull_meV": 50, "gap_hint_eV": 0.05}
        m = {"force_eV_A": 0.2, "peak_stress_GPa": 3.0, "softest_cm1": 25}
        self.assertEqual(gates.level1(r, p), "screen")
        self.assertEqual(gates.level2(r, m, p), "recheck_modes")
        self.assertEqual(gates.level2(r, {**m, "softest_cm1": None}, p), "unscored")
        self.assertEqual(gates.level2(r, {**m, "softest_cm1": 26}, p), "eligible")
        self.assertEqual(gates.level2({**r, "source": "prototype"}, m, p), "volume")
        self.assertEqual(gates.level2(r, {**m, "peak_stress_GPa": 3.1}, p), "relax")
        self.assertEqual(gates.level2({**r, "atoms": 21}, m, p), "large_cell")
        self.assertEqual(gates.level1(r, Policy(gap_eV=0)), "gap_hint")
        with self.assertRaises(ValueError):
            Policy(hull_meV=-1)
        with self.assertRaises(ValueError):
            gates.shortlist([], -1)
        self.assertEqual(gates.shortlist(self.replay[1], 0), [])

    def test_archived_selection_and_gpu_counts(self):
        summary, records, queue, waiting = self.replay
        self.assertEqual(summary, load("summary.json"))
        self.assertEqual(len(remaining := set(waiting)), 5637)
        self.assertTrue(remaining.isdisjoint(r["formula"] for r in records))
        self.assertEqual(summary["formulas"], 6040)
        self.assertEqual(summary["eligible_by_source"], {"MP": 3, "prototype": 82})
        self.assertEqual(len(queue), 8)
        self.assertEqual(queue[0]["id"], "mp-1017629")
        self.assertEqual(queue[0]["route"], "audit")
        timing = load("timing.json")
        self.assertEqual(len(self.models), timing["cells"])
        probes = [k for k, m in self.models.items() if "softest_cm1" in m]
        self.assertEqual(len(probes), timing["gamma_checks"])
        self.assertEqual(
            sum(6 * self.index[k]["atoms"] for k in probes), timing["displaced"]
        )
        completed = set(summary["selected"])
        second = gates.screen(
            self.names, self.index, self.models, Policy(), 8, completed
        )
        self.assertTrue(completed.isdisjoint(second[0]["selected"]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            gates.write(path, *self.replay)
            for filename in (
                "queue.csv",
                "decisions.csv",
                "summary.json",
                "unbuilt.csv",
            ):
                self.assertEqual(
                    (path / filename).read_bytes(), (OUT / filename).read_bytes()
                )
            gates.write(path, *second)
            self.assertEqual(
                (path / "queue.csv").read_bytes(), (OUT / "next.csv").read_bytes()
            )

    def test_two_atom_spring_removes_only_translations(self):
        h = np.kron([[1.0, -1.0], [-1.0, 1.0]], np.eye(3))
        target = np.full(3, np.sqrt(1.5) * WAVENUMBER)
        np.testing.assert_allclose(optical([1.0, 2.0], h), target)
        np.testing.assert_allclose(optical([1.0, 2.0], -h), -target)


class HigherLevels(unittest.TestCase):
    def test_evidence_needs_same_phase_pressure_and_complete_checks(self):
        record = {"id": "test", "formula": "ABH3", "target_GPa": 0}
        dense = {
            "bands": {"sampled_gap_eV": 0.0},
            "stress_pressure_GPa": 0.2,
            "max_atomic_force_eV_A": 0,
        }
        spin = {"absolute_magnetization_muB": 0.0, "spin_minus_dense_meV_atom": 0.01}
        follow = {
            "material_id": "test",
            "formula": "ABH3",
            "target_GPa": 0,
            "full_dispersion": True,
            "cells": {"dense": dense, "spin": spin, "relax": dense},
        }
        mock = Evidence(
            "ABH3",
            0,
            "test",
            320,
            "synthetic test only",
            metal=True,
            hull_consistent=True,
            phonons_clear=True,
            nuclear_effects_checked=True,
            epc=1.0,
            wlog_K=1000,
            sensitivity_low_K=305,
        )
        self.assertEqual(gate_review.review(record)["level3"], "need_bands")
        self.assertEqual(
            gate_review.review(record, followup=follow)["level5"], "blocked"
        )
        self.assertEqual(
            gate_review.review(record, None, follow, mock)["level5"], "qualifies"
        )
        for key, value in [
            ("epc", None),
            ("wlog_K", 0),
            ("sensitivity_low_K", 300),
            ("nuclear_effects_checked", None),
        ]:
            e = replace(mock, **{key: value})
            self.assertNotEqual(
                gate_review.review(record, None, follow, e)["level5"], "qualifies"
            )
        for mismatch in (replace(mock, phase="different"), replace(mock, GPa=10)):
            with self.assertRaises(ValueError):
                gate_review.review(record, None, follow, mismatch)
        for negative in (
            {"full_dispersion": False},
            {"probes": {"M": {"minimum_nontranslation_cm1": -1}}},
            {"comparison": {"restricted_hull_gap_meV_atom": 71}},
        ):
            test = gate_review.review(record, None, {**follow, **negative}, mock)
            self.assertEqual(test["level5"], "blocked")

    def test_pilot_logs_match_review(self):
        pilot = metal_results.analyze()
        check_report(pilot, load("mp-1017629/results.json"))
        self.assertFalse(pilot["full_dispersion"])
        self.assertEqual(pilot["probes"]["Gamma"]["negative_nontranslation"], 0)
        self.assertGreater(pilot["probes"]["M"]["negative_nontranslation"], 0)
        self.assertGreater(pilot["probes"]["R"]["negative_nontranslation"], 0)
        for point, count in (("M8", 1), ("R8", 3)):
            probe = pilot["probes"][point]
            self.assertEqual(len(probe["frequencies_cm1"]), count)
            self.assertEqual(probe["negative_nontranslation"], count)
        self.assertTrue(
            all(s["relaxed"] < 0 for s in load("sensitivity.json").values())
        )

    def test_fixed_cells_and_competing_energies(self):
        fixed = gate_dft.collect(OUT, gate_dft.selected(OUT, [2, 3, 4, 5, 6, 7, 8]))
        check_report(fixed, load("fixed.json"))
        check_report(competition.analyze(), load("trial-LiTiH3/results.json"))
        reviewed = gate_review.audit(OUT)
        self.assertEqual(len(reviewed), 8)
        self.assertEqual(sum(r["level3"] == "pass" for r in reviewed), 2)
        self.assertEqual(sum(r["level3"] == "recheck_gap" for r in reviewed), 3)
        self.assertEqual(reviewed[0]["level4"], "recheck_imaginary_modes")
        self.assertEqual(reviewed[1]["level4"], "lower_energy_mixture")
        self.assertAlmostEqual(
            reviewed[1]["restricted_excess_meV_atom"], 321.08, places=2
        )
        self.assertTrue(all(r["level5"] == "blocked" for r in reviewed))
        with TemporaryDirectory() as tmp:
            result = Path(tmp) / "review.csv"
            gates.write_csv(result, reviewed, list(reviewed[0]))
            self.assertEqual(result.read_bytes(), (OUT / "review.csv").read_bytes())
