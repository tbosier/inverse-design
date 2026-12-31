"""Track representation and numerical proposal generation."""

import numpy as np

from .engine import refine


def mesh(width, controls=100):
    # Grade the mesh at the zero-speed endpoint. Horizontal positions are fixed.
    return width * np.linspace(0, 1, controls + 2) ** 3


def initial(x, drop, kind):
    t = x / x[-1]
    if kind == "line":
        z = t * drop
    elif kind == "sag":
        z = t * drop + x[-1] * t * (1 - t)
    elif kind == "ripple":
        z = drop * t * (1 + 0.35 * np.sin(6 * np.pi * t))
    else:
        raise ValueError(kind)
    return np.sqrt(z[1:-1])


def optimize_track(oracle, x, drop, kind):
    start = initial(x, drop, kind)
    initial_time = oracle(start)[0]
    result = refine(
        oracle, start, 1e-10, np.sqrt(drop + 2 * x[-1]), gradient=True, iterations=3000
    )
    return {
        "roots": result.x,
        "seconds": float(result.fun),
        "initial": float(initial_time),
        "evaluations": result.nfev + 1,
        "iterations": result.nit,
        "converged": bool(result.success),
    }
