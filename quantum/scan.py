"""Run frozen-coordinate PBE calculations for LuBeH8 using archived cells."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from ase.io import read

from superconductors.collect import RESULTS
from superconductors.distort import STEP, mode
from superconductors.measure import run_program

# Norm of the displacement of all eight H atoms together, in angstrom.
GRID = (0.0, 0.02, 0.08, 0.16, 0.25, 0.36, 0.5, 0.68, 0.90, 1.15)


def reference(pressure, mesh):
    return RESULTS / f"LuBeH8-{pressure}" / f"odd-displace-k{mesh}"


def label(pressure, mesh, q, axis="x"):
    tag = "" if axis == "x" else axis + "-"
    return f"{tag}scan-{pressure}-k{mesh}-{round(1000 * q):04d}"


def basis(a):
    u = mode(a, True)
    v = np.zeros_like(u)
    be = list(a.symbols).index("Be")
    for i, s in enumerate(a.symbols):
        if s == "H":
            signs = np.sign(a.get_distance(be, i, mic=True, vector=True))
            v[i] = signs * [1.0, 1.0, -2.0] * np.prod(signs) / np.sqrt(48)
    rows = np.stack([u.ravel(), v.ravel()])
    np.testing.assert_allclose(rows @ rows.T, np.eye(2), atol=1e-12)
    return u, v


def direction(a, axis):
    u, v = basis(a)
    return {"x": u, "y": v, "test": np.cos(np.pi / 12) * u + np.sin(np.pi / 12) * v}[
        axis
    ]


def radial(a):
    """Unit outward displacement per H in a cubic cage."""
    be = list(a.symbols).index("Be")
    vec = np.zeros_like(a.positions)
    for i, s in enumerate(a.symbols):
        if s == "H":
            r = a.get_distance(be, i, mic=True, vector=True)
            vec[i] = np.sign(r) / np.sqrt(3)
    return vec


def prepare(root, pressure, mesh, q, axis="x", *, shift=0.0, name=None):
    source = reference(pressure, 8) / "pw.in"
    a = read(source, format="espresso-in")
    u = direction(a, axis)
    if axis == "x":
        a.positions += (q - STEP) * u
    else:
        a.positions += q * u - STEP * mode(a, True)
    if shift:
        a.positions += shift * radial(a)
    folder = root / (name or label(pressure, mesh, q, axis))
    folder.mkdir(exist_ok=True)
    header = source.read_text().split("ATOMIC_POSITIONS")[0]
    header = re.sub(
        r"K_POINTS automatic\s+8 8 8  0 0 0",
        f"K_POINTS automatic\n{mesh} {mesh} {mesh}  0 0 0",
        header,
    )
    if f"{mesh} {mesh} {mesh}  0 0 0" not in header:
        raise ValueError("Unexpected mesh")
    entries = "".join(
        f"{s} {x:.10f} {y:.10f} {z:.10f}\n"
        for s, (x, y, z) in zip(a.symbols, a.positions)
    )
    text = header + "ATOMIC_POSITIONS angstrom\n" + entries
    file = folder / "pw.in"
    if file.exists() and file.read_text() != text:
        raise RuntimeError(f"Changed inputs. Use a new directory for {folder.name}")
    file.write_text(text)
    return folder


def complete(p):
    if not p.exists():
        return False
    s = p.read_text()
    return (
        "JOB DONE." in s
        and "convergence has been achieved" in s
        and "convergence NOT achieved" not in s
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--ranks", type=int, default=4)
    cli.add_argument("--pools", type=int, default=1)
    cli.add_argument("--pressures", type=int, nargs="+", default=[50, 100])
    cli.add_argument("--meshes", type=int, nargs="+", default=[8, 4])
    cli.add_argument("--q", type=float, nargs="+", default=GRID)
    cli.add_argument("--axis", choices=["x", "y", "test"], default="x")
    args = cli.parse_args()
    if not all((args.root / "nc" / f"{e}.upf").exists() for e in ("Lu", "Be", "H")):
        raise ValueError("Run superconductors.fetch with this root first.")
    jobs = [
        (p, k, q, args.axis)
        for k in args.meshes
        for q in args.q
        for p in args.pressures
        if not (args.axis == "x" and q == STEP and k in (4, 8))
        and not (q == 0 and args.axis != "x")
    ]

    def execute(t):
        path = prepare(args.root, *t)
        if not complete(path / "pw.out"):
            print("start", path.name, flush=True)
            run_program(path, args.ranks, "pw.x", "pw", args.pools)
            if not complete(path / "pw.out"):
                raise RuntimeError(path)
        print("done", path.name, flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute, jobs))


if __name__ == "__main__":
    main()
