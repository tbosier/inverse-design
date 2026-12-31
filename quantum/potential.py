"""Interpolate frozen-coordinate energies and projected forces with cage symmetry."""

import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline

SCANS = Path(__file__).resolve().parent / "data" / "scans.csv"
INTERNAL = SCANS.with_name("internal.csv")


def load(path=SCANS):
    with path.open() as f:
        return [
            {k: (v if k == "axis" else float(v)) for k, v in row.items()}
            for row in csv.DictReader(f)
        ]


class Cut:
    def __init__(self, rows, *, forces=True):
        self.q = np.array([r["q_A"] for r in rows])
        self.energy = np.array([r["delta_eV"] for r in rows])
        grad = np.array([r["gradient_eV_A"] for r in rows])
        if self.q[0] != 0 or self.energy[0] != 0 or abs(grad[0]) > 1e-5:
            raise ValueError("Cut must begin at a symmetric, zero-referenced origin")
        grad[0] = 0
        if forces:
            self.curve = CubicHermiteSpline(
                self.q, self.energy, grad, extrapolate=False
            )
        else:
            self.curve = CubicSpline(
                self.q, self.energy, bc_type=((1, 0.0), "not-a-knot"), extrapolate=False
            )
        self.limit = self.q[-1]
        self.end_slope = float(self.curve(self.limit, 1))
        if self.end_slope <= 0:
            raise ValueError("Extend scan to confine both sides")

    def __call__(self, x):
        # Only the corners of the square lie outside the measured circle.
        radius = np.abs(x)
        extra = np.maximum(radius - self.limit, 0.0)
        return self.curve(np.minimum(radius, self.limit)) + extra * self.end_slope

    def minimum(self):
        extrema = self.curve.derivative().roots(extrapolate=False)
        points = np.r_[self.q, extrema[np.isfinite(extrema)]]
        values = self(points)
        i = np.argmin(values)
        return float(points[i]), float(values[i])


class Surface:
    """Two symmetry cuts give the angular mean and the first sixfold harmonic."""

    def __init__(self, rows, pressure, k, *, forces=True):
        group = [r for r in rows if r["target_GPa"] == pressure and r["k"] == k]
        self.tests = [r.copy() for r in group if r["axis"] == "test"]
        self.cuts = {}
        for axis in ["x", "y"]:
            part = [r for r in group if r["axis"] == axis]
            if part:
                if axis == "x":
                    self.origin = part[0]
                else:
                    part = [self.origin, *part]
                self.cuts[axis] = Cut(part, forces=forces)
        if "x" not in self.cuts:
            raise ValueError(f"No scan at {pressure} GPa on grid {k}")
        self.limit = self.cuts["x"].limit
        if any(c.limit != self.limit for c in self.cuts.values()):
            raise ValueError("Different radial ranges")

    def __call__(self, x, y):
        radius = np.hypot(x, y)
        weight = (1 + np.cos(6 * np.arctan2(y, x))) / 2
        return weight * self.cuts["x"](radius) + (1 - weight) * self.cuts["y"](radius)

    def test_angles(self):
        result = []
        for row in self.tests:
            r = row["q_A"]
            prediction = self(r * np.cos(np.pi / 12), r * np.sin(np.pi / 12))
            result.append(
                {"q_A": r, "error_meV": float(1000 * (prediction - row["delta_eV"]))}
            )
        return result
