import unittest

import numpy as np

from examples.cooling import design_cooler
from inverse_design import Constraint, Observation, Problem, Variable, solve
from inverse_design.engine import bracket_batch, evolve


class EngineTests(unittest.TestCase):
    def test_parallel_boxes(self):
        goals = np.array([[0.25, 0.4], [0.9, 0.7], [0.52, 0.05]])

        def cost(x):
            return np.sum((x - goals[:, None]) ** 2, axis=-1)

        ans, loss = evolve(cost, np.full_like(goals, 0.5), np.random.default_rng(8), 75)
        np.testing.assert_allclose(ans, goals, atol=1e-4)
        self.assertTrue((loss < 1e-8).all())

    def test_scalar_brackets(self):
        target = np.array([-4.0, 0.3, 6.5])
        found, _ = bracket_batch(lambda x: (x - target) ** 2, -np.ones(3), np.ones(3))
        np.testing.assert_allclose(found, np.clip(target, -1, 1), atol=1e-8)

    def test_fit_and_cost(self):
        def measure(x):
            return {"pred": 2 * x["a"], "expense": x["a"] ** 2}

        result = solve(
            Problem(
                [Variable("a", -1, 10)],
                measure,
                {"expense": 1},
                observations=[Observation("pred", 10, 1)],
            )
        )
        self.assertAlmostEqual(result.design["a"], 4.0, places=5)
        self.assertAlmostEqual(result.cost + result.observation_loss, 20.0)

    def test_step_and_hard_limit(self):
        result = solve(
            Problem(
                [Variable("n", 1, 11, step=3)],
                lambda x: x,
                {"n": -1},
                constraints=[Constraint("n", high=9.5)],
            )
        )
        self.assertEqual(result.design["n"], 7)

    def test_infeasible(self):
        with self.assertRaisesRegex(ValueError, "No feasible"):
            solve(
                Problem(
                    [Variable("x", 1, 2)],
                    lambda x: x,
                    {"x": 1},
                    constraints=[Constraint("x", low=3)],
                ),
                generations=2,
            )

    def test_multiple_grid_moves_with_continuous_reoptimization(self):
        def model(x):
            area = x["width"] * x["height"]
            return {"price": 3 * area + x["height"], "capacity": area}

        spec = Problem(
            [Variable("width", 1, 10, step=0.5), Variable("height", 1, 8)],
            model,
            {"price": 1},
            constraints=[Constraint("capacity", low=30, scale=30)],
        )
        solution = solve(spec, seed=23)
        self.assertEqual(solution.design["width"], 10)
        self.assertGreaterEqual(solution.metrics["capacity"], 30)
        self.assertAlmostEqual(solution.cost, 93, places=4)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Variable("x", 1, 1)
        with self.assertRaises(ValueError):
            Variable("x", 0, 1, -1)
        with self.assertRaises(ValueError):
            Observation("x", 0, 0)
        with self.assertRaises(ValueError):
            Constraint("x", low=2, high=1)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            solve(
                Problem([Variable("x", 0, 1)], lambda x: {"y": float("nan")}, {"y": 1})
            )

    def test_example_against_discrete_sweep(self):
        fit, result = design_cooler()
        self.assertLessEqual(result.metrics["temperature_C"], 72)
        self.assertGreaterEqual(result.metrics["gap_mm"], 1.5)
        self.assertEqual(result.design["fins"] % 1, 0)
        self.assertAlmostEqual(fit.design["h"], 60.124067, places=4)
        # Compute the minimum feasible fan speed independently at each fin count.
        fins = np.arange(8, 45)
        speed = (1 / ((47 / 180 - 0.04) * (0.01 + 0.004 * fins) * fit.design["h"])) ** (
            1 / 0.7
        )
        ok = (speed <= 1) & ((100 - 1.2 * fins) / (fins - 1) >= 1.5)
        costs = 4 + 0.62 * fins + 0.15 * 180 * np.maximum(speed, 0.2) ** 3
        self.assertAlmostEqual(result.cost, costs[ok].min(), places=5)
