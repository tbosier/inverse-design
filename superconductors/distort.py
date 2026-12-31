"""Independent frozen displacement along a hydrogen cage distortion at Gamma."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.io import read, write
from scipy.constants import atomic_mass, c, electron_volt

from .collect import EV_A3_IN_GPA, RESULTS, snapshot
from .electronic import relaxed
from .measure import run_program

# The distortion length is the norm over all atomic Cartesian components.
STEP = 0.02


def mode(a, odd=False):
    # Stretch x while contracting y about the Be site. Swapping x and y is
    # a crystal symmetry and reverses the whole mode. Thus E(q) == E(-q).
    be = next(i for i, s in enumerate(a.symbols) if s == "Be")
    vector = np.zeros_like(a.positions)
    for i, s in enumerate(a.symbols):
        if s == "H":
            r = a.get_distance(be, i, mic=True, vector=True)
            vector[i] = np.sign(r) * [1.0, -1.0, 0.0]
            # Opposite cage halves have the same displacement in the odd mode.
            if odd:
                vector[i] *= np.prod(np.sign(r))
    if np.count_nonzero(vector) != 16:
        raise ValueError("Not the cubic cage")
    return vector / np.linalg.norm(vector)


def prepare(root, pressure, k, odd=False):
    parent = root / f"cage-Lu{pressure}-k4"
    a = relaxed(parent / "pw.out")
    out = root / (("odd-" if odd else "") + f"distort-Lu{pressure}-k{k}")
    out.mkdir(exist_ok=True, parents=True)
    a.positions += STEP * mode(a, odd)
    settings = {
        "control": {
            "calculation": "scf",
            "outdir": "./scratch",
            "prefix": "cage",
            "pseudo_dir": "../nc",
            "tstress": True,
            "tprnfor": True,
            "verbosity": "high",
            "disk_io": "low",
        },
        "system": {
            "ecutwfc": 90,
            "ecutrho": 360,
            "occupations": "smearing",
            "smearing": "mv",
            "degauss": 0.02,
            "nbnd": 27,
        },
        "electrons": {
            "conv_thr": 1.0e-9,
            "mixing_beta": 0.38,
            "electron_maxstep": 120,
            "diago_david_ndim": 4,
        },
    }
    write(
        out / "pw.in",
        a,
        format="espresso-in",
        pseudopotentials={s: s + ".upf" for s in a.symbols},
        input_data=settings,
        kpts=(k,) * 3,
    )
    return out


def analyze(a, b, pressure, k, odd=False):
    v = mode(a, odd)
    np.testing.assert_allclose(a.get_forces().ravel() @ v.ravel(), 0.0, atol=1e-5)
    np.testing.assert_allclose(b.positions - a.positions, v * STEP, atol=4e-5)
    curvature = -np.sum(b.get_forces() * v) / STEP
    mass = np.sum(a.get_masses()[:, None] * v * v) * atomic_mass
    freq = (
        np.sign(curvature)
        * np.sqrt(abs(curvature) * electron_volt * 1.0e20 / mass)
        / (2 * np.pi * c * 100)
    )
    return {
        "target_GPa": pressure,
        "k": k,
        "step_A": STEP,
        "curvature_eV_A2": float(curvature),
        "mode_signed_cm1": float(freq),
        "distorted_GPa": float(-np.mean(b.get_stress()[:3]) * EV_A3_IN_GPA),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--odd", action="store_true")
    p.add_argument("--ranks", type=int, default=3)
    p.add_argument("--ks", type=int, nargs="+", default=[4, 8])
    p.add_argument("--pressures", type=int, nargs="+", default=[100, 50])
    args = p.parse_args()
    rows = []
    for pressure in args.pressures:
        base = args.root / f"cage-Lu{pressure}-k4" / "pw.out"
        while not base.is_file() or "JOB DONE." not in base.read_text():
            time.sleep(2)
        for k in args.ks:
            folder = prepare(args.root, pressure, k, args.odd)
            run_program(folder, args.ranks, "pw.x", "pw")
            a = relaxed(base)
            b = read(folder / "pw.out", format="espresso-out")
            row = analyze(a, b, pressure, k, args.odd)
            print(row, flush=True)
            tag = "odd-" if args.odd else ""
            snapshot(
                folder,
                RESULTS / f"LuBeH8-{pressure}" / (tag + f"displace-k{k}"),
                ["pw"],
            )
            rows.append(row)
            (RESULTS / (tag + "distortions.json")).write_text(
                json.dumps(rows, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
