"""Small, exhaustive comparisons for the simulated material search."""

import importlib.util
import unittest

import numpy as np

TORCH = importlib.util.find_spec("torch") is not None
if TORCH:
    import torch

    from quantum.materials import generate, literature, reduced
    from quantum.optimizer import audit, grover_step, optimize
    from quantum.speed import ising, objective


@unittest.skipUnless(TORCH, "Install the optional quantum extra")
class Search(unittest.TestCase):
    def test_ising_matches_cardinality_penalty(self):
        gain = np.array([0.4, 0.7, 0.8, 0.2])
        cost = np.array(
            [[0, 0.25, 0, 0], [0.25, 0, 0, 0], [0, 0, 0, 0.25], [0, 0, 0.25, 0]]
        )
        bits = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
        spins = 2 * bits - 1
        for k in [1, 2, 3]:
            j, h = ising(gain, cost, k)
            energy = objective(bits, gain, cost) - 2 * (bits.sum(axis=1) - k) ** 2
            encoded = spins @ h + 0.5 * (spins @ j * spins).sum(axis=1)
            np.testing.assert_allclose(
                energy - energy[0], encoded - encoded[0], atol=1e-12
            )
            self.assertEqual(bits[encoded.argmax()].sum(), k)

    def test_amplification_matches_amplitude_formula(self):
        for count in (0, 1, 2, 7, 8):
            phase = torch.ones(8, dtype=torch.float64)
            phase[:count] = -1
            state = torch.ones_like(phase) / np.sqrt(8)
            theta = np.arcsin(np.sqrt(count / 8))
            for j in range(8):
                self.assertAlmostEqual(
                    state[:count].square().sum().item(),
                    np.sin((2 * j + 1) * theta) ** 2,
                    places=12,
                )
                state = grover_step(state, phase)
                self.assertAlmostEqual(state.square().sum().item(), 1.0, places=12)

    def test_ranking_ties_masks_and_padding(self):
        columns = (
            [0, 1, 2, 1, 1, 4, 1],
            [330, 299, 420, 300, 300, 430, 300],
            [False] + [True] * 6,
        )
        for cap, expected in [(None, [3, 4, 6]), (2, [2]), (0, [])]:
            sim = optimize(*columns, cap=cap, trials=16)
            check = audit(sim, *columns, cap=cap)
            self.assertEqual(check["optimal_indices"], expected)
            if expected:
                self.assertGreaterEqual(check["optimum_hits"], 12)
            else:
                self.assertEqual(check["without_candidate"], 16)
            self.assertEqual(sim["amplitudes"], 8)

    def test_empty_and_singleton(self):
        with self.assertRaises(ValueError):
            optimize([], [], [])
        r = optimize([0], [300], [True], trials=3)
        self.assertEqual(r["winners"], [0, 0, 0])
        with self.assertRaises(ArithmeticError):
            audit(r, [0], [299], [True])

    def test_generated_compositions_are_held_out(self):
        self.assertEqual(reduced("BeLuH8"), reduced("Lu2Be2H16"))
        self.assertEqual(reduced("Ba(AuH2)2"), reduced("Au2BaH4"))
        data = [
            {"composition": c}
            for row in literature()
            if (c := reduced(row["formula"])) is not None
        ]
        seen = {row["composition"] for row in data}
        pool = list(generate(data))
        self.assertTrue(seen.isdisjoint(row["composition"] for row in pool))
        self.assertEqual(len(pool), len({(r["composition"], r["GPa"]) for r in pool}))
        self.assertTrue(
            all(reduced(row["formula"]) == row["composition"] for row in pool[::13])
        )


if __name__ == "__main__":
    unittest.main()
