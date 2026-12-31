"""Reusable numerical search and a small model/measurement/constraints API."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def refine(value, start, lower, upper, *, gradient=False, iterations=300):
    """Bounded local minimization. The optional gradient is returned alongside the loss."""
    start = np.asarray(start, dtype=float)
    bounds = list(
        zip(np.broadcast_to(lower, start.shape), np.broadcast_to(upper, start.shape))
    )
    return minimize(
        value,
        start,
        method="L-BFGS-B",
        bounds=bounds,
        jac=gradient,
        options={
            "maxiter": iterations,
            "ftol": 1e-14,
            "gtol": 1e-10,
            "maxls": 40,
            "maxcor": 15,
        },
    )


def bracket_batch(cost, lower, upper, steps=52):
    """Minimize an array of independent unimodal scalar costs by golden section."""
    a, b = np.broadcast_arrays(
        np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    )
    rate = (np.sqrt(5.0) - 1.0) / 2.0
    l, r = b - rate * (b - a), a + rate * (b - a)
    fl, fr = cost(l), cost(r)
    for _ in range(steps):
        left = fl < fr
        a, b = np.where(left, a, l), np.where(left, r, b)
        l, r = b - rate * (b - a), a + rate * (b - a)
        f = cost(np.where(left, l, r))
        fl, fr = np.where(left, f, fr), np.where(left, fl, f)
    x = (a + b) / 2
    return x, cost(x)


def evolve(cost, start, rng, generations, sigma=0.22):
    """Full covariance CMA-ES on one or more boxes, scaled to [0,1].

    start has shape (batch, variables). cost scores (batch, population, variables).
    The incumbent is always retained, including when generations is zero.
    """
    mean = np.asarray(start, dtype=float).copy()
    batch, d = mean.shape
    size = 4 + int(3 * np.log(d))
    parents = size // 2
    weights = np.log((size + 1) / 2) - np.log(np.arange(1, parents + 1))
    weights /= weights.sum()
    eff = 1 / (weights @ weights)
    cc = (4 + eff / d) / (d + 4 + 2 * eff / d)
    cs = (eff + 2) / (d + eff + 5)
    c1 = 2 / ((d + 1.3) ** 2 + eff)
    cmu = min(1 - c1, 2 * (eff - 2 + 1 / eff) / ((d + 2) ** 2 + eff))
    damp = 1 + 2 * max(0, np.sqrt((eff - 1) / (d + 1)) - 1) + cs
    expected = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d**2))
    cov = np.broadcast_to(np.eye(d), (batch, d, d)).copy()
    pc, ps = np.zeros_like(mean), np.zeros_like(mean)
    step = np.full((batch, 1), float(sigma))
    best = mean.copy()
    score = cost(mean[:, None])[:, 0].copy()
    for k in range(1, generations + 1):
        vals, basis = np.linalg.eigh(cov)
        scale = np.sqrt(np.maximum(vals, 1e-15))
        z = rng.normal(size=(batch, size, d))
        proposal = (z * scale[:, None]) @ basis.swapaxes(1, 2)
        points = np.clip(mean[:, None] + step[:, None] * proposal, 0, 1)
        values = cost(points)
        rank = np.argsort(values, axis=1)[:, :parents]
        elite = np.take_along_axis(points, rank[..., None], axis=1)
        win = values[np.arange(batch), rank[:, 0]]
        best = np.where((win < score)[:, None], elite[:, 0], best)
        score = np.minimum(win, score)
        moves = (elite - mean[:, None]) / step[:, None]
        y = weights @ moves
        mean = weights @ elite
        whitened = ((y[:, None] @ basis) / scale[:, None]) @ basis.swapaxes(1, 2)
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * eff) * whitened[:, 0]
        norm = np.linalg.norm(ps, axis=1, keepdims=True)
        h = norm / np.sqrt(1 - (1 - cs) ** (2 * k)) < (1.4 + 2 / (d + 1)) * expected
        pc = (1 - cc) * pc + h * np.sqrt(cc * (2 - cc) * eff) * y
        carry = 1 - c1 - cmu + c1 * (~h) * cc * (2 - cc)
        cov = (
            carry[..., None] * cov
            + c1 * pc[:, :, None] * pc[:, None, :]
            + cmu * moves.swapaxes(1, 2) @ (weights[:, None] * moves)
        )
        step = np.clip(step * np.exp((cs / damp) * (norm / expected - 1)), 1e-10, 2)
    return best, score


@dataclass(frozen=True)
class Variable:
    name: str
    low: float
    high: float
    step: float | None = None

    def __post_init__(self):
        if (
            not self.name
            or not np.isfinite([self.low, self.high]).all()
            or self.low >= self.high
        ):
            raise ValueError("A variable needs a name and finite, increasing bounds")
        if self.step is not None and (not np.isfinite(self.step) or self.step <= 0):
            raise ValueError("Manufacturing step must be positive and finite")


@dataclass(frozen=True)
class Constraint:
    """Hard bound on a model output, with a scale for the search penalty."""

    metric: str
    low: float = -np.inf
    high: float = np.inf
    scale: float = 1.0

    def __post_init__(self):
        if not self.low <= self.high or not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Check constraint bounds and scale")


@dataclass(frozen=True)
class Observation:
    metric: str
    measured: float
    sigma: float

    def __post_init__(self):
        if not np.isfinite([self.measured, self.sigma]).all() or self.sigma <= 0:
            raise ValueError(
                "An observation needs a finite value and positive uncertainty"
            )


@dataclass(frozen=True)
class Problem:
    variables: Sequence[Variable]
    model: Callable[[dict[str, float]], Mapping[str, float]]
    objectives: Mapping[str, float]
    constraints: Sequence[Constraint] = ()
    observations: Sequence[Observation] = ()


@dataclass(frozen=True)
class Solution:
    design: dict[str, float]
    metrics: dict[str, float]
    cost: float
    observation_loss: float
    evaluations: int


def solve(problem: Problem, *, seed=0, generations=60) -> Solution:
    """Search weighted economic cost + standardized squared measurement errors.

    Return the best feasible incumbent. Polish continuous variables at the
    winning manufacturing choices and at adjacent grid points.
    """
    variables = problem.variables
    if not variables or len({v.name for v in variables}) != len(variables):
        raise ValueError("Supply at least one variable with unique names")
    if generations < 0:
        raise ValueError("generations must be non-negative")
    free = [i for i, v in enumerate(variables) if v.step is None]
    evaluations = 0
    incumbent = None

    def evaluate(point):
        nonlocal evaluations, incumbent
        design = {}
        for v, f in zip(variables, point):
            offset = f * (v.high - v.low)
            if v.step is not None:
                ticks = np.floor((v.high - v.low) / v.step + 1e-12)
                offset = min(ticks, np.rint(offset / v.step)) * v.step
            design[v.name] = float(np.clip(v.low + offset, v.low, v.high))
        metrics = {k: float(v) for k, v in problem.model(design).items()}
        evaluations += 1
        if not np.isfinite(list(metrics.values())).all():
            raise ValueError("Model produced nonfinite output")
        cost = sum(w * metrics[m] for m, w in problem.objectives.items())
        error = sum(
            ((metrics[o.metric] - o.measured) / o.sigma) ** 2
            for o in problem.observations
        )
        margins = np.array(
            [
                signed / c.scale
                for c in problem.constraints
                for signed in (metrics[c.metric] - c.low, c.high - metrics[c.metric])
                if signed != np.inf
            ]
        )
        if not np.isfinite([cost, error]).all() or not np.all(np.isfinite(margins)):
            raise ValueError(
                "Nonfinite objective, observation loss or constraint violation"
            )
        if np.all(margins >= 0) and (incumbent is None or cost + error < incumbent[0]):
            incumbent = (cost + error, design, metrics, cost, error)
        return cost + error, margins

    def penalized(point):
        value, margins = evaluate(point)
        gap = -np.minimum(margins, 0).sum()
        return value + 1e4 * (gap + gap**2)

    def population(xs):
        return np.array([[penalized(x) for x in xs[0]]])

    winners, _ = evolve(
        population,
        np.full((1, len(variables)), 0.5),
        np.random.default_rng(seed),
        generations,
    )

    def polish(point):
        if not free:
            evaluate(point)
            return

        def local(x):
            p = point.copy()
            p[free] = x
            return evaluate(p)

        if not problem.constraints:
            refine(lambda x: local(x)[0], point[free], 0, 1)
            return
        # Penalties guide the population. Supply the actual constraints to
        # the local solver so it can follow a curved feasibility boundary.
        result = minimize(
            lambda x: local(x)[0],
            point[free],
            method="SLSQP",
            bounds=[(0, 1)] * len(free),
            constraints={"type": "ineq", "fun": lambda x: local(x)[1] - 1e-10},
            options={"ftol": 1e-11, "maxiter": 200},
        )
        local(result.x)

    polish(winners[0].copy())
    discrete = [i for i, v in enumerate(variables) if v.step is not None]
    visited = set()
    # A grid change can become beneficial only after retuning continuous
    # settings. Double a successful step until it stops helping or hits a bound.
    while discrete:
        center = winners[0].copy()
        if incumbent is not None:
            center = np.array(
                [(incumbent[1][v.name] - v.low) / (v.high - v.low) for v in variables]
            )
        key = tuple(center[discrete])
        if key in visited:
            break
        visited.add(key)
        for i in discrete:
            v = variables[i]
            step = v.step / (v.high - v.low)
            for direction in (-1, 1):
                index = round(center[i] / step)
                limit = int(np.floor(1 / step + 1e-12))
                available = limit - index if direction > 0 else index
                jump = 1
                while available > 0:
                    neighbor = center.copy()
                    value = index + direction * min(jump, available)
                    neighbor[i] = min(value * step, 1)
                    previous = incumbent
                    polish(neighbor)
                    if incumbent is previous or jump >= available:
                        break
                    jump *= 2
    if incumbent is None:
        raise ValueError(f"No feasible design found in {evaluations} evaluations")
    return Solution(*incumbent[1:], evaluations)
