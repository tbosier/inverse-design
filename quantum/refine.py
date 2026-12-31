"""Check how internal relaxation changes the suspect small-displacement stiffness."""

import argparse
from pathlib import Path

import numpy as np
from ase.io import read

from .scan import complete, label, prepare, radial, run_program

CHECK_Q = {8: (0.02, 0.08, 0.16, 0.36), 12: (0.02,)}


def internal_name(mesh, pressure, tag):
    prefix = "internal" if mesh == 8 else f"internal-k{mesh}"
    return f"{prefix}-{pressure}-{tag}"


def run(args, pressure, shift, tag, q=0.0):
    folder = prepare(
        args.root,
        pressure,
        args.mesh,
        q,
        shift=shift,
        name=internal_name(args.mesh, pressure, tag),
    )
    if not complete(folder / "pw.out"):
        run_program(folder, args.ranks, "pw.x", "pw", args.pools)
    if not complete(folder / "pw.out"):
        raise RuntimeError(folder)
    return read(folder / "pw.out", format="espresso-out")


def relax(args, p):
    """Secant steps on the single internal parameter of the cubic structure."""
    original = read(
        args.root / label(p, args.mesh, 0) / "pw.out", format="espresso-out"
    )
    vectors = radial(original)
    prev = 0.0
    f_prev = float((original.get_forces() * vectors).sum() / 8)
    delta = 0.01
    for i in range(1, 8):
        if abs(delta) > 0.06:
            raise RuntimeError("Unphysical cage shift")
        a = run(args, p, delta, f"step{i}")
        f = float((a.get_forces() * vectors).sum() / 8)
        print(p, i, delta, f, flush=True)
        if np.linalg.norm(a.get_forces(), axis=1).max() < 0.0005:
            return delta
        prev, delta, f_prev = delta, delta - f * (delta - prev) / (f - f_prev), f
    raise RuntimeError("Cage force failed to converge")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--ranks", type=int, default=4)
    cli.add_argument("--pools", type=int, default=2)
    cli.add_argument("--mesh", type=int, choices=(8, 12), default=8)
    args = cli.parse_args()
    shifts = {p: relax(args, p) for p in (50, 100)}
    for q in CHECK_Q[args.mesh]:
        for p, shift in shifts.items():
            a = run(args, p, shift, f"q{round(q * 1000):04d}", q)
            print(p, q, a.get_potential_energy(), flush=True)


if __name__ == "__main__":
    main()
