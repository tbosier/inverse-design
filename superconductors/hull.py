"""Find the best composition-conserving mixture over a finite reference library."""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog


def phase_lp(target, candidate_energy, references):
    """Input energies are eV for the supplied cell, not for a formula unit.

    For a fixed composition at fixed pressure the lower convex envelope is a
    linear program in nonnegative amounts of each comparison cell. Fractional
    amounts represent macroscopic phase fractions. The candidate is excluded
    from the competitor set to avoid a trivial solution when it lies below it.
    """
    elements = sorted(target)
    if not target or min(target.values()) <= 0:
        raise ValueError("Invalid composition")
    eligible = {k: (s, e) for k, (s, e) in references.items() if set(s) <= set(target)}
    names = sorted(eligible)
    if not names:
        raise ValueError("No relevant phases")
    a = np.array([[eligible[k][0].get(el, 0) for k in names] for el in elements], float)
    b = np.array([target[el] for el in elements], float)
    c = np.array([eligible[k][1] for k in names], float)
    if np.any(a < 0) or np.any(a.sum(axis=0) <= 0) or not np.all(np.isfinite(c)):
        raise ValueError("Invalid reference cell")
    # Removing any per-element energy offset leaves the optimum unchanged.
    offset = np.linalg.lstsq(a.T, c, rcond=None)[0]
    cost = c - a.T @ offset
    result = linprog(cost, A_eq=a, b_eq=b, bounds=(0, None), method="highs")
    if not result.success:
        raise ValueError(result.message)
    x = result.x
    residual = float(np.abs(a @ x - b).max())
    dual = result.eqlin.marginals
    dual_gap = float(abs(result.fun - b @ dual))
    if (
        residual > 1e-8
        or x.min() < -1e-8
        or dual_gap > 1e-8
        or (cost - a.T @ dual).min() < -1e-8
    ):
        raise ArithmeticError("Invalid LP certificate")
    # These libraries are small enough to check the result independently by
    # enumerating vertices of the nonnegative atom-balance polytope.
    best = np.inf
    count = 0
    rank = np.linalg.matrix_rank(a)
    for k in range(1, rank + 1):
        for cols in combinations(range(len(names)), k):
            small = a[:, cols]
            y, _, r, _ = np.linalg.lstsq(small, b, rcond=None)
            if r != k or y.min() <= 1e-9 or max(abs(small @ y - b)) > 1e-8:
                continue
            count += 1
            best = min(best, c[list(cols)] @ y)
    energy = float(c @ x)
    if not np.isclose(energy, best, atol=1e-7, rtol=0):
        raise ArithmeticError("LP and vertex enumeration disagree")
    excess = (candidate_energy - energy) * 1000 / sum(target.values())
    return {
        "eligible": names,
        "weights": {k: float(v) for k, v in zip(names, x) if v > 1e-9},
        "balanced_vertices": count,
        "reference_eV": energy,
        "excess_meV_atom": float(excess),
        "restricted_hull_gap_meV_atom": max(0.0, float(excess)),
        "max_atom_imbalance": residual,
        "duality_gap_eV": dual_gap,
        "enumeration_error_eV": float(abs(energy - best)),
    }
