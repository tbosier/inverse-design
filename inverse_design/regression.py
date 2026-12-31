"""Small symbolic searches over observations. No simulator, labels or reference curves."""

from fractions import Fraction
from itertools import combinations, product

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

# Learn g(y) = a + b f(x). The transforms on the two axes are independent.
TRANSFORMS = ("identity", "log", "reciprocal", "exp", "power", "exponential")
PARAMETRIC = {"power", "exponential"}


def transform(name, z, k=None, inverse=False):
    if name == "identity":
        return z
    if name == "reciprocal":
        return 1 / z
    if name == "log":
        return np.exp(z) if inverse else np.log(z)
    if name == "exp":
        return np.log(z) if inverse else np.exp(z)
    if name == "power":
        return z ** (1 / k if inverse else k)
    if name == "exponential":
        return np.log(z) / k if inverse else np.exp(k * z)
    raise ValueError(name)


def predict(model, x):
    fx = transform(model["x"], np.asarray(x), model["kx"])
    return transform(
        model["y"], model["a"] + model["b"] * fx, model["ky"], inverse=True
    )


def simple(value, tolerance=2e-6):
    rational = float(Fraction(float(value)).limit_denominator(16))
    return rational if abs(rational - value) <= tolerance else float(value)


def symbolic_fit(x, y, check_x, check_y):
    """Variable projection fits the two linear coefficients at each nonlinear step."""
    fits = []
    for fx, gy in product(TRANSFORMS, repeat=2):
        variable = [name in PARAMETRIC for name in (fx, gy)]

        def fit(params, details=False, fx=fx, gy=gy, variable=variable):
            it = iter(params)
            kx, ky = [float(next(it)) if free else None for free in variable]
            u = transform(fx, x, kx)
            v = transform(gy, y, ky)
            du, dv = u - u.mean(), v - v.mean()
            b = (du @ dv) / max(du @ du, 1e-50)
            a = v.mean() - b * u.mean()
            if details:
                return {
                    "x": fx,
                    "y": gy,
                    "a": float(a),
                    "b": float(b),
                    "kx": kx,
                    "ky": ky,
                }
            return (dv - b * du) / max(np.std(v), 1e-25)

        params = []
        if any(variable):
            params = least_squares(
                fit,
                np.full(sum(variable), 1.5),
                bounds=(0.05, 12),
                max_nfev=60,
                gtol=1e-12,
            ).x
        model = fit(params, True)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            error = np.sqrt(np.mean((predict(model, check_x) - check_y) ** 2))
        if not np.isfinite(error):
            continue
        complexity = sum(variable) + (fx != "identity") + (gy != "identity")
        score = error / max(np.std(check_y), 1e-12) + 1e-6 * complexity
        fits.append(dict(**model, rmse=float(error), score=float(score)))
    fits.sort(key=lambda m: m["score"])
    if not fits:
        raise ValueError("No valid transform model")
    return fits


def ratios(triples):
    u, v = (triples[:, 1:] / triples[:, :1]).T
    # Child order is arbitrary. Include both orders after splitting networks.
    return np.r_[u, v], np.r_[v, u]


def infer_junction(training, validation):
    if min(len(training), len(validation)) < 3:
        raise ValueError("Need at least three independent junctions in each set")
    x, y = ratios(training)
    fits = symbolic_fit(x, y, *ratios(validation))
    winner = fits[0]
    equation = {k: simple(v) if k in ("a", "b") else v for k, v in winner.items()}
    # Pool fitted parameters only when the data make them indistinguishable.
    exponent = None
    if (
        winner["x"] == winner["y"] == "power"
        and abs(winner["kx"] - winner["ky"]) < 1e-5
        and winner["score"] < 1e-3
    ):
        exponent = (winner["kx"] + winner["ky"]) / 2
        equation["kx"] = equation["ky"] = exponent
    return {
        "raw": winner,
        "model": equation,
        "exponent": exponent,
        "runners_up": fits[1:4],
        "candidates": len(TRANSFORMS) ** 2,
        "train_rows": len(training),
        "validation_rows": len(validation),
    }


def infer_change(settings, responses):
    """Regress the observed response on disclosed settings, then freeze forecasts."""
    fits = symbolic_fit(settings, responses, settings, responses)
    model = fits[0].copy()
    for name in ("a", "b", "kx", "ky"):
        if model[name] is not None:
            model[name] = simple(model[name])
    return {"raw": fits[0], "model": model, "runners_up": fits[1:4]}


# Sparse time series regression. Both coordinates choose their own terms.
BASIS = ("1", "u", "u^2", "u^3", "u^4", "sin", "cos", "exp", "log1p")
PAIRS = tuple(combinations(range(len(BASIS)), 2))


def library(u):
    return np.column_stack(
        (
            np.ones_like(u),
            u,
            u**2,
            u**3,
            u**4,
            np.sin(u),
            np.cos(u),
            np.exp(u),
            np.log1p(u),
        )
    )


def series(terms, u):
    columns = library(u)
    return sum(columns[:, BASIS.index(name)] * v for name, v in terms.items())


def infer_path(elapsed, xy):
    """Fit two sparse series with one common rescaling of elapsed time."""
    t = elapsed / elapsed[-1]
    span = np.ptp(xy, axis=0)

    def fit(rate, details=False):
        matrix = library(t * rate)
        best = np.full(2, np.inf)
        terms = [None, None]
        for ij in PAIRS:
            A = matrix[:, ij]
            coefs = np.linalg.lstsq(A, xy, rcond=None)[0]
            losses = np.mean(((A @ coefs - xy) / span) ** 2, axis=0)
            for j in np.flatnonzero(losses < best):
                best[j] = losses[j]
                terms[j] = {BASIS[i]: float(c) for i, c in zip(ij, coefs[:, j])}
        return terms if details else best.sum()

    grid = np.linspace(0.15, 12, 160)
    i = int(np.argmin([fit(w) for w in grid]))
    rate = minimize_scalar(
        fit,
        bounds=(grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]),
        method="bounded",
        options={"xatol": 1e-10},
    ).x
    raw = fit(rate, True)
    scale = float(np.median([abs(c) for eq in raw for c in eq.values()]))
    normalized = [{k: c / scale for k, c in eq.items()} for eq in raw]
    compact = [{k: simple(c, 5e-4) for k, c in eq.items()} for eq in normalized]

    def error(terms):
        fitted = scale * np.column_stack([series(eq, t * rate) for eq in terms])
        return float(np.max(np.linalg.norm(fitted - xy, axis=1)) / np.linalg.norm(span))

    chosen = compact if error(compact) < 5e-4 else normalized
    return {
        "terms": chosen,
        "raw": raw,
        "scale": scale,
        "rate": float(rate),
        "seconds": float(elapsed[-1]),
        "error": error(chosen),
        "basis": list(BASIS),
        "support_pairs": len(PAIRS) ** 2,
    }
