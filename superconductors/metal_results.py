"""Archive and replay the small-cell electronic and phonon checks."""

import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ase.io import read, write

from .collect import snapshot
from .electronic import relaxed
from .gates import OUT
from .metal_pilot import BOUNDARY, TARGETED, boundary_input, seed
from .scandium_results import check_report, details
from .verify import get_log
from .zero_results import gap

PILOT = OUT / "mp-1017629"


def modes(log):
    raw = re.findall(
        r"freq\s*\(\s*(\d+)\)\s*=\s*[-+.\dEe]+\s*\[THz\]\s*=\s*([-+.\dEe]+)", log
    )
    if [int(i) for i, _ in raw] != list(range(1, 16)):
        raise ValueError("Expected all 15 modes of a five-site cell")
    return [float(f) for _, f in raw]


def vector(values):
    data = np.fromstring(values, sep=" ").reshape(15, 2)
    return data[:, 0] + 1j * data[:, 1]


def eigenvectors(path):
    sections = re.split(r"freq\s*\([^\n]+\n", path.read_text())[1:]
    return np.column_stack(
        [
            vector(" ".join(re.findall(r"\(\s*([-+.\d\s]+)\)", part)[:5]))
            for part in sections
        ]
    )


def matched_modes(case, folder, log):
    """Only the requested, symmetry-isolated hydrogen modes have physical meaning."""
    irrep = TARGETED[case]
    if (folder / "ph.in").read_text() != boundary_input(case) or re.findall(
        r"Representation #\s*(\d+)", log
    ) != [str(irrep)]:
        raise ValueError("Unexpected DFPT subspace")
    patterns = ET.parse(folder / "patterns.1.xml")
    block = patterns.findall(f".//REPRESENTION.{irrep}//DISPLACEMENT_PATTERN")
    basis = np.column_stack([vector(p.text) for p in block])
    n = basis.shape[1]
    np.testing.assert_allclose(basis[:6], 0, atol=1e-6)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(n), atol=1e-6)
    reference = folder.parent / case[0] / "boundary.dyn"
    unstable = np.flatnonzero(np.array(modes(reference.read_text())) < 0)
    if len(unstable) != n:
        raise ValueError("Expected the full unstable subspace")

    # Rotations inside the triply degenerate R subspace are arbitrary.
    def verify(vectors):
        overlap = np.linalg.svd(basis.conj().T @ vectors, compute_uv=False)
        np.testing.assert_allclose(overlap, 1, atol=1e-5)

    verify(eigenvectors(reference)[:, unstable])
    dense = eigenvectors(folder / "boundary.dyn")
    projection = np.linalg.norm(basis.conj().T @ dense, axis=0)
    selected = np.flatnonzero(projection > 0.999)
    if len(selected) != n:
        raise ValueError("Could not identify the repeated modes")
    verify(dense[:, selected])
    return selected


def wall(log, program):
    matches = re.findall(program + r"\s+:.*CPU\s+(?:(\d+)m\s*)?([0-9.]+)s WALL", log)
    minutes, seconds = matches[-1]
    return round(int(minutes or 0) * 60 + float(seconds), 2)


def check_cell(actual, ref):
    np.testing.assert_array_equal(actual.numbers, ref.numbers)
    np.testing.assert_allclose(actual.cell, ref.cell, atol=2e-5)
    np.testing.assert_allclose(actual.positions, ref.positions, atol=2e-5)


def verify_pw(folder, grid, *, optimize=False, spin=False):
    """Check the phase calculation settings before interpreting a result."""
    log = get_log(folder)
    final = log.rsplit("iteration #", 1)[-1]
    if (
        "convergence has been achieved" not in final
        or "eigenvalues not converged" in final
        or "Program stopped by user request" in log
    ):
        raise ValueError(f"Incomplete electronic check in {folder}")
    inputs = (folder / "pw.in").read_text()
    mesh = [
        int(t) for t in inputs.split("K_POINTS automatic\n")[1].splitlines()[0].split()
    ]
    if mesh != [grid] * 3 + [0] * 3:
        raise ValueError("Wrong electronic grid")
    for label, expected in (
        ("kinetic-energy cutoff", 90),
        ("charge density cutoff", 360),
        (r"width \(Ry\)", 0.015),
    ):
        if float(re.search(label + r"\s*=\s*([.\d]+)", log)[1]) != expected:
            raise ValueError(f"Unexpected {label}")
    if bool(re.search(r"nspin\s*=\s*2", inputs)) != spin:
        raise ValueError("Unexpected spin setting")
    if ("'vc-relax'" in inputs) != optimize or (
        optimize and float(re.search(r"\bpress\s*=\s*([-\d.]+)", inputs)[1]) != 0
    ):
        raise ValueError("Wrong target or relaxation method")
    return log


def spin_details(log, a, dense):
    return {
        "absolute_magnetization_muB": float(
            re.findall(r"absolute magnetization\s*=\s*([-\d.]+)", log)[-1]
        ),
        "spin_minus_dense_meV_atom": (
            a.get_potential_energy() - dense["energy_eV_cell"]
        )
        * 1000
        / len(a),
    }


def analyze(root=None):
    cells = {}
    checks = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "pw.out"
        for case in ["relax", "dense", "spin", *BOUNDARY]:
            folder = PILOT / case
            phonon = case == "dense" or case in BOUNDARY
            if root:
                src = root / ("pilot-" + case)
                names = ["pw"] + (["ph"] if phonon else [])
                if case == "dense":
                    names.append("dynmat")
                snapshot(src, folder, names)
                if case == "dense":
                    shutil.copyfile(src / "modes", folder / "modes")
                if phonon:
                    dyn = "gamma.dyn" if case == "dense" else "boundary.dyn"
                    shutil.copyfile(src / dyn, folder / dyn)
                if case in TARGETED:
                    shutil.copyfile(
                        src / "scratch/_ph0/pilot.phsave/patterns.1.xml",
                        folder / "patterns.1.xml",
                    )
            grid = 10 if case in ("dense", "spin") else (8 if case.endswith("8") else 6)
            pw = verify_pw(folder, grid, optimize=case == "relax", spin=case == "spin")
            path.write_text(pw)
            if case == "relax":
                initial = read(path, format="espresso-out", index=0)
                check_cell(initial, seed())
                ref = relaxed(path)
                a = ref
                if root:
                    write(PILOT / "relaxed.cif", ref)
            else:
                a = read(path, format="espresso-out")
                check_cell(a, ref)
            info = details(a)
            info["grid"] = grid
            info["pw_wall_s"] = wall(pw, "PWSCF")
            if case in ("dense", "relax"):
                info["bands"] = gap(path)
            elif case == "spin":
                info.update(spin_details(pw, a, cells["dense"]))
            cells[case] = info
            if not phonon:
                continue
            log = get_log(folder, "ph")
            reps = log.count("Representation #")
            if reps == 0 or log.count("Convergence has been achieved") != reps:
                raise ValueError("DFPT did not converge")
            if case not in TARGETED and "Not done in this run" in log:
                raise ValueError("Incomplete DFPT calculation")
            q = BOUNDARY.get(case, (0.0, 0.0, 0.0))
            actual = [
                float(v)
                for v in (folder / "ph.in").read_text().splitlines()[-1].split()
            ]
            np.testing.assert_allclose(actual, q)
            computed = re.search(r"Calculation of q =([^\n]*)", log)[1].split()
            np.testing.assert_allclose(list(map(float, computed)), q)
            freq = modes(log)
            dyn = "gamma.dyn" if case == "dense" else "boundary.dyn"
            np.testing.assert_allclose(
                freq, modes((folder / dyn).read_text()), atol=1e-5
            )
            reviewed = freq
            if case in TARGETED:
                indices = matched_modes(case, folder, log)
                reviewed = freq = [freq[i] for i in indices]
            if case == "dense":
                get_log(folder, "dynmat")
                if "asr='crystal'" not in (folder / "dynmat.in").read_text():
                    raise ValueError("Missing acoustic sum rule")
                freq = modes((folder / "modes").read_text())
                order = np.argsort(np.abs(freq))
                if max(abs(freq[i]) for i in order[:3]) > 0.1:
                    raise ValueError("Acoustic sum rule failed")
                reviewed = [freq[i] for i in order[3:]]
            checks["Gamma" if case == "dense" else case] = {
                "q_2pi_a": list(q),
                "selected_irrep": TARGETED.get(case),
                "frequencies_cm1": freq,
                "minimum_nontranslation_cm1": min(reviewed),
                "negative_nontranslation": sum(v < 0 for v in reviewed),
                "ph_wall_s": wall(log, "PHONON"),
            }
    return {
        "formula": "MgNiH3",
        "material_id": "mp-1017629",
        "target_GPa": 0,
        "cells": cells,
        "probes": checks,
        "full_dispersion": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    data = analyze(args.archive)
    result = PILOT / "results.json"
    if args.archive:
        result.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    else:
        check_report(data, json.loads(result.read_text()))
    for name, r in data["probes"].items():
        print(name, r["minimum_nontranslation_cm1"], "cm^-1")
