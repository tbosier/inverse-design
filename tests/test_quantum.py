"""Independent physics limits and numerical consistency of the optional solver."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from quantum.potential import Surface, load

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from quantum import neural
    from quantum.solver import DEUTERIUM, HYDROGEN, KINETIC, Box, finite_difference


class Surfaces(unittest.TestCase):
    def test_symmetry_and_forces(self):
        for p in (50, 100):
            s = Surface(load(), p, 8)
            for axis, c in s.cuts.items():
                np.testing.assert_allclose(c(-c.q), c.energy, atol=1e-10)
                np.testing.assert_allclose(
                    s(c.q, 0) if axis == "x" else s(0, c.q), c.energy, atol=1e-10
                )
                self.assertAlmostEqual(c.curve(0, 1), 0)
            r = np.linspace(0, 1, 50)
            angle = 0.18
            values = [
                s(r * np.cos(a), r * np.sin(a))
                for a in [angle, -angle, angle + np.pi / 3]
            ]
            np.testing.assert_allclose(values[0], values[1])
            np.testing.assert_allclose(values[0], values[2])
            self.assertEqual(len(s.test_angles()), 3)
            self.assertLess(
                max(abs(test["error_meV"]) for test in s.test_angles()), 0.3
            )

    def test_held_out_points_cannot_affect_fit(self):
        rows = load()
        s = Surface(rows, 50, 8)
        for r in rows:
            if r["axis"] == "test":
                r["delta_eV"] += 1.0
        other = Surface(rows, 50, 8)
        self.assertEqual(s(0.25, 0.12), other(0.25, 0.12))
        self.assertAlmostEqual(
            other.test_angles()[0]["error_meV"] - s.test_angles()[0]["error_meV"],
            -1000.0,
        )


@unittest.skipUnless(TORCH, "Install the optional quantum extra")
class NuclearMotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_box(self):
        box = Box(51, 1.25, 2)
        h = box.hamiltonian(box.r2 * 0)
        result = h.solve(8, 6)
        unit = KINETIC / HYDROGEN * (np.pi / (2 * 1.25)) ** 2
        np.testing.assert_allclose(
            result.energies.numpy(), unit * np.array([2, 5, 5, 8, 10, 10])
        )
        self.assertAlmostEqual(result.probability().sum().item(), 1.0)
        self.assertAlmostEqual(result.probability(300).sum().item(), 1.0)
        self.assertAlmostEqual(
            result.probability(300, 1)[25, 25].item(),
            result.probability()[25, 25].item(),
        )
        with self.assertRaises(ValueError):
            result.probability(-1)
        with self.assertRaises(ValueError):
            h.solve(52, 2)
        with self.assertRaises(ValueError):
            box.hamiltonian(box.r2, mass=0)
        with self.assertRaises(ValueError):
            box.hamiltonian(np.ones(51))

    def test_oscillator_mass_and_collective_coordinate(self):
        for mass in [HYDROGEN, DEUTERIUM]:
            for cells in [1, 4]:
                box = Box(95, 1.5, 1)
                h = box.hamiltonian(0.5 * box.r2, mass, cells)
                calc = h.solve(60, 3)
                spacing = np.sqrt(2 * KINETIC / mass)
                np.testing.assert_allclose(
                    calc.energies.numpy(),
                    spacing * np.array([0.5, 1.5, 2.5]),
                    atol=1e-9,
                )
                self.assertAlmostEqual(
                    (calc.probability() * box.r2).sum().item(),
                    spacing / (2 * cells),
                    places=8,
                )

    def test_double_well_against_finite_differences(self):
        def potential(x):
            return 2 * (x**2 - 0.32**2) ** 2

        box = Box(127, 1.4, 1)
        h = box.hamiltonian(potential)
        result = h.solve(60, 4)
        _, energies, _ = finite_difference(potential, 1.4)
        self.assertGreater(result.energies[1], result.energies[0])
        np.testing.assert_allclose(result.energies.numpy(), energies, atol=1e-6)
        self.assertAlmostEqual(
            h.rayleigh(result.states[:, 0]).item(), energies[0], places=6
        )

    def test_variational_state(self):
        s = Surface(load(), 50, 8)
        model, _ = neural.fit(Box(39, s.limit, 2).hamiltonian(s), steps=45)
        box = Box(63, s.limit, 2)
        h = box.hamiltonian(s)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "w.npz"
            neural.save(model, path)
            score = neural.evaluate(neural.restore(path), h, h.solve(20, 2))
        self.assertEqual(score["parameters"], 152)
        self.assertGreater(score["fidelity"], 0.999)
        self.assertLess(abs(score["energy_difference_meV"]), 0.1)


if __name__ == "__main__":
    unittest.main()
