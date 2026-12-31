"""Fast, optional CHGNet probes for ambient screening. No Tc or hull prediction."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.io import read
from scipy.constants import atomic_mass, c, electron_volt
from scipy.linalg import null_space

from .gates import FORCE, SITES, STRESS, Policy, level1
from .metal_pilot import seed

STEP = 0.02
WAVENUMBER = np.sqrt(electron_volt / (1e-20 * atomic_mass)) / (2 * np.pi * c * 100)


def optical(masses, hessian):
    """Remove translations and diagonalize the mass-weighted Gamma Hessian."""
    sqrt_m = np.sqrt(np.repeat(masses, 3))
    translations = np.tile(np.eye(3), (len(masses), 1)) * sqrt_m[:, None]
    basis = null_space(translations.T)
    dyn = (hessian + hessian.T) / (2 * sqrt_m[:, None] * sqrt_m[None, :])
    eig = np.linalg.eigvalsh(basis.T @ dyn @ basis)
    return np.sign(eig) * np.sqrt(np.abs(eig)) * WAVENUMBER


def predict(model, atoms):
    from pymatgen.core import Structure

    cells = [
        Structure(a.cell.array, list(a.symbols), a.get_scaled_positions())
        for a in atoms
    ]
    out = model.predict_structure(cells, task="efs", batch_size=32)
    return out if isinstance(out, list) else [out]


def pressure(p):
    return -float(np.trace(p["s"])) / 3


def fit_cubic(model, names):
    """Bracket P=0 along the cubic lattice coordinate only."""

    def build(sides):
        cells = []
        for formula, side in zip(names, sides, strict=True):
            a = Atoms(
                formula,
                scaled_positions=seed().get_scaled_positions(),
                cell=np.eye(3) * side,
                pbc=True,
            )
            cells.append(a)
        return cells

    def evaluate(sides):
        return np.array([pressure(p) for p in predict(model, build(sides))])

    low, high = np.full(len(names), 2.8), np.full(len(names), 5.4)
    bracketed = (evaluate(low) > 0) & (evaluate(high) < 0)
    for _ in range(9):
        middle = (low + high) / 2
        compressive = evaluate(middle) > 0
        low = np.where(compressive, middle, low)
        high = np.where(compressive, high, middle)
    return build((low + high) / 2), bracketed


def curvature(model, cells, step=STEP):
    """Use paired force differences at fixed cell, with bounded GPU batches."""

    def displaced():
        for tag, a in cells.items():
            for d in range(3 * len(a)):
                for sign in (-1, 1):
                    b = a.copy()
                    b.positions.flat[d] += sign * step
                    yield tag, d, sign, b

    from itertools import islice

    stream = displaced()
    h = {k: np.zeros((3 * len(a), 3 * len(a))) for k, a in cells.items()}
    while batch := list(islice(stream, 96)):
        out = predict(model, [item[3] for item in batch])
        for (tag, d, sign, _), p in zip(batch, out, strict=True):
            h[tag][:, d] -= sign * p["f"].astype(float).ravel() / (2 * step)
    return {k: optical(a.get_masses(), h[k])[0] for k, a in cells.items()}


def measurements(root, device, policy, calibrate=False):
    import torch
    from chgnet.model.model import CHGNet

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Use --device cpu if CUDA is unavailable")
    model = CHGNet.load(model_name="0.3.0", use_device=device)
    rows = json.loads((root / "index.json").read_text())
    if not calibrate:
        rows = {k: r for k, r in rows.items() if level1(r, policy) == "screen"}
    cells = {
        k: Atoms(**v)
        for k, v in json.loads((root / "cells.json").read_text()).items()
        if k in rows
    }
    tags = [k for k, r in rows.items() if r["source"] == "prototype"]
    predict(model, [seed()])
    start = time.perf_counter()
    new, ok = (
        fit_cubic(model, [rows[k]["formula"] for k in tags])
        if tags
        else ([], np.array([], dtype=bool))
    )
    bracket = dict(zip(tags, ok.tolist(), strict=True))
    cells.update(zip(tags, new, strict=True))
    if not cells or any(k not in cells for k, r in rows.items() if r.get("atoms")):
        raise ValueError("Missing cells for the model screen")
    lattice = time.perf_counter()
    output = {}
    probes = {}
    for (tag, a), p in zip(cells.items(), predict(model, cells.values()), strict=True):
        stress = p["s"]
        peak = float(np.max(np.abs(np.linalg.eigvalsh((stress + stress.T) / 2))))
        force = float(np.max(np.linalg.norm(p["f"], axis=1)))
        r = {
            "pressure_GPa": round(pressure(p), 5),
            "peak_stress_GPa": round(peak, 5),
            "force_eV_A": round(force, 6),
        }
        if tag in bracket:
            r.update(
                bracketed=bracket[tag],
                a_A=round(float(a.cell[0, 0]), 6) if bracket[tag] else None,
            )
        output[tag] = r
        if (
            bracket.get(tag, True)
            and len(a) <= SITES
            and force <= FORCE
            and peak <= STRESS
        ):
            probes[tag] = a
    equilibrium = time.perf_counter()
    for tag, soft in curvature(model, probes).items():
        output[tag]["softest_cm1"] = round(float(soft), 2)
    elapsed = time.perf_counter()
    timing = {
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "cells": len(cells),
        "prototypes": len(new),
        "bracketed": int(ok.sum()),
        "gamma_checks": len(probes),
        "displaced": sum(6 * len(a) for a in probes.values()),
        "volume_seconds": lattice - start,
        "force_seconds": equilibrium - lattice,
        "gamma_seconds": elapsed - equilibrium,
    }
    (root / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
    print(json.dumps(timing, indent=2))
    return output


def sensitivity(geometry, device):
    """Compare the same cell and three displacement sizes with the pilot."""
    from chgnet.model.model import CHGNet

    model = CHGNet.load(model_name="0.3.0", use_device=device)
    cell = read(geometry, format="espresso-out" if geometry.suffix == ".out" else "cif")
    cells = {"input": seed(), "relaxed": cell}
    checks = {}
    for dx in (0.01, 0.02, 0.04):
        results = curvature(model, cells, dx)
        checks[str(dx)] = {
            name: round(float(soft), 2) for name, soft in results.items()
        }
    return checks


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument(
        "--calibrate",
        action="store_true",
        help="Include controls and Level 1 deferrals",
    )
    cli.add_argument("--hull-meV", type=float, default=Policy.hull_meV)
    cli.add_argument("--gap-eV", type=float, default=Policy.gap_eV)
    cli.add_argument(
        "--compare",
        type=Path,
        help="Re-evaluate only the pilot against a relaxed CIF or pw.out",
    )
    args = cli.parse_args()
    if args.compare:
        out = sensitivity(args.compare, args.device)
        name = "sensitivity.json"
        print(out)
    else:
        out = measurements(
            args.root, args.device, Policy(args.hull_meV, args.gap_eV), args.calibrate
        )
        name = "model.json"
    (args.root / name).write_text(
        json.dumps(out, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
