import unittest

import numpy as np

from inverse_design.audit import balance_exponent, reference
from inverse_design.networks import loads, trees
from inverse_design.physics import transit, unit_cost
from inverse_design.regression import infer_change, infer_junction, predict


class PhysicsTests(unittest.TestCase):
    def test_tree_enumeration_and_masks(self):
        for count, expected in [(2, 2), (3, 8), (4, 52)]:
            parents, masks = trees(count)
            self.assertEqual(len(parents), expected)
            self.assertEqual(len(set(map(tuple, parents))), expected)
            for parent, mask in zip(parents, masks, strict=True):
                self.assertEqual(mask[parent == 0].sum(), 2**count - 1)
                np.testing.assert_array_equal(mask[:count], 2 ** np.arange(count))
                for j in range(count + 1, len(parent) + 1):
                    branches = mask[parent == j]
                    self.assertEqual(branches.sum(), mask[j - 1])
                    self.assertNotEqual(len(branches), 1)
        np.testing.assert_array_equal(
            loads(np.array([[1, 5, 12]])), [[1, 5, 6, 12, 13, 17, 18]]
        )

    def test_power_and_volume_terms(self):
        self.assertAlmostEqual(
            unit_cost(2, 5, 0.2, 3, 4), 5 * 5 * 0.2 / (2 * np.pi) + 12 * np.pi
        )

    def test_straight_track_and_gradient(self):
        x = np.linspace(0, 10, 18)
        v = np.sqrt(x)
        duration, grad, elapsed = transit(x, v, 9.81)
        self.assertAlmostEqual(duration, 20 / np.sqrt(10 * 9.81))
        self.assertAlmostEqual(duration, elapsed[-1])
        self.assertGreater(duration, reference(10, 10, 9.81))
        v[4:10] += 0.5
        grad = transit(x, v, 9.81)[1]
        for i in range(1, len(x) - 1):
            delta = np.zeros_like(v)
            delta[i] = 1e-6
            estimate = (
                transit(x, v + delta, 9.81)[0] - transit(x, v - delta, 9.81)[0]
            ) / 2e-6
            self.assertAlmostEqual(estimate, grad[i - 1], places=7)

    def test_off_grid_relation_and_broken_parent(self):
        rng = np.random.default_rng(123)
        r = rng.uniform(0.4, 1, (400, 2))
        k = 3.734
        triples = np.c_[np.sum(r**k, axis=1) ** (1 / k), r]
        fit = infer_junction(triples[:300], triples[300:])
        self.assertAlmostEqual(fit["exponent"], k, places=6)
        self.assertAlmostEqual(balance_exponent(triples), k, places=9)
        rng.shuffle(triples[:, 0])
        self.assertIsNone(infer_junction(triples[:300], triples[300:])["exponent"])

    def test_non_affine_hypothesis(self):
        x = np.linspace(2, 8, 10)
        y = 0.7 + 0.3 * x**2
        result = infer_change(x, y)
        np.testing.assert_allclose(
            predict(result["model"], [3.5, 5.5]), [4.375, 9.775], atol=1e-6
        )
