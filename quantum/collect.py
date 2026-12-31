"""Archive the completed electronic scans and extract forces and energies."""

import argparse
import csv
import gzip
import io
import re
from pathlib import Path

import numpy as np
from ase.io import read

from superconductors.collect import EV_A3_IN_GPA, snapshot
from superconductors.distort import STEP

from .refine import CHECK_Q, internal_name
from .scan import GRID, basis, complete, direction, label, radial, reference

DATA = Path(__file__).resolve().with_name("data")
TEST_Q = (0.16, 0.36, 0.5)


def check_doublet(a, pressure):
    """Accept arbitrary rotations of the degenerate DFPT eigenvectors."""
    lines = (reference(pressure, 8).parent / "modes").read_text().splitlines()
    indices = [i for i, line in enumerate(lines) if "freq (" in line][:2]
    modes = np.array(
        [
            [
                [float(v) for v in line.strip(" ()").split()]
                for line in lines[i + 1 : i + 11]
            ]
            for i in indices
        ]
    )
    np.testing.assert_allclose(modes[:, :, 1::2], 0, atol=1e-6)
    overlap = modes[:, :, ::2].reshape(2, -1) @ np.stack(basis(a)).reshape(2, -1).T
    np.testing.assert_allclose(np.linalg.svd(overlap, compute_uv=False), 1, atol=2e-6)


def sample(folder, a0, k, r, axis):
    log = gzip.decompress((folder / "pw.out.gz").read_bytes()).decode()
    if (
        not all(t in log for t in ["JOB DONE.", "convergence has been achieved"])
        or "convergence NOT" in log
    ):
        raise ValueError(f"Unconverged {folder}")
    if not re.search(
        rf"K_POINTS automatic\s+{k} +{k} +{k} +0 +0 +0", (folder / "pw.in").read_text()
    ):
        raise ValueError(f"Wrong electronic grid in {folder}")
    a = read(io.StringIO(log), format="espresso-out")
    if list(a.symbols) != list(a0.symbols):
        raise ValueError(f"Wrong atom order in {folder}")
    u = direction(a0, axis)
    np.testing.assert_allclose(a.cell, a0.cell, atol=2e-5)
    np.testing.assert_allclose(a.positions, a0.positions + r * u, atol=2e-5)
    f = a.get_forces()
    if r == 0:
        for vector in basis(a0):
            np.testing.assert_allclose(np.sum(f * vector), 0.0, atol=1e-5)
    return {
        "axis": axis,
        "q_A": r,
        "energy_eV": a.get_potential_energy(),
        "gradient_eV_A": float(-np.sum(f * u)),
        "pressure_GPa": float(-np.mean(a.get_stress()[:3]) * EV_A3_IN_GPA),
        "max_force_eV_A": float(np.linalg.norm(f, axis=1).max()),
        "irreducible_k": int(re.findall(r"number of k points=\s*(\d+)", log)[-1]),
    }


def collect(root, meshes):
    rows = []
    for pressure in (50, 100):
        a0 = read(reference(pressure, 8) / "pw.in", format="espresso-in")
        a0.positions -= STEP * direction(a0, "x")
        check_doublet(a0, pressure)
        for k in meshes:
            axes = {"x": GRID}
            if k in (4, 8):
                axes["y"] = GRID[1:]
            if k == 8:
                axes["test"] = TEST_Q
            for axis, grid in axes.items():
                for q in grid:
                    folder = DATA / "raw" / label(pressure, k, q, axis)
                    if axis == "x" and q == STEP and k in (4, 8):
                        folder = reference(pressure, k)
                    elif root:
                        src = root / folder.name
                        if not complete(src / "pw.out"):
                            raise RuntimeError(src)
                        snapshot(src, folder, ["pw"])
                    values = sample(folder, a0, k, q, axis)
                    if q == 0:
                        e0 = values["energy_eV"]
                    rows.append(
                        dict(
                            target_GPa=pressure,
                            k=k,
                            **values,
                            delta_eV=values["energy_eV"] - e0,
                        )
                    )
    return rows


def collect_internal(root, k):
    """Check the independent change in the symmetry-preserving H coordinate."""
    rows = []
    for pressure in (50, 100):
        base = read(reference(pressure, 8) / "pw.in", format="espresso-in")
        base.positions -= STEP * direction(base, "x")
        unit = radial(base)

        def archive(tag, pressure=pressure):
            folder = DATA / "raw" / internal_name(k, pressure, tag)
            if root:
                snapshot(root / folder.name, folder, ["pw"])
            return folder

        for i in range(1, 8):
            folder = archive(f"step{i}")
            a = read(folder / "pw.in", format="espresso-in")
            shift = float(((a.positions - base.positions) * unit).sum() / 8)
            np.testing.assert_allclose(
                a.positions, base.positions + shift * unit, atol=1e-9
            )
            values = sample(folder, a, k, 0.0, "x")
            if values["max_force_eV_A"] < 0.0005:
                break
        else:
            raise ValueError("Unconverged internal coordinate")
        e0 = values["energy_eV"]
        for q in (0.0, *CHECK_Q[k]):
            if q:
                values = sample(archive(f"q{round(q * 1000):04d}"), a, k, q, "x")
            rows.append(
                {
                    "target_GPa": pressure,
                    "k": k,
                    "steps": i,
                    "shift_per_H_A": shift,
                    **values,
                    "delta_eV": values["energy_eV"] - e0,
                }
            )
    return rows


def table(path, rows, writing):
    if writing:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open() as f:
            saved = list(csv.DictReader(f))
        for row, expected in zip(rows, saved, strict=True):
            if row["axis"] != expected["axis"]:
                raise ValueError("Axis mismatch")
            for key, value in row.items():
                if key != "axis":
                    np.testing.assert_allclose(
                        value, float(expected[key]), rtol=1e-8, atol=1e-8
                    )
    print("Checked", len(rows), "rows of", path.name)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--archive",
        type=Path,
        help="Copy logs from this scratch directory and write the CSV. Omit to verify the archive.",
    )
    args = cli.parse_args()
    table(DATA / "scans.csv", collect(args.archive, [4, 8, 12]), args.archive)
    table(
        DATA / "internal.csv",
        collect_internal(args.archive, 8) + collect_internal(args.archive, 12),
        args.archive,
    )


if __name__ == "__main__":
    main()
