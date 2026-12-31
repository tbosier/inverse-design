"""Collect relaxed crystals, projected states, evidence and energy comparisons."""

import argparse
import csv
import gzip
import json
import re
import shutil
from pathlib import Path

import numpy as np
import spglib
from ase.io import read, write

from .bonding import descriptor, raw_state
from .cells import distances
from .cubic import CUBIC
from .electronic import BINARY, relaxed

RESULTS = Path(__file__).resolve().with_name("results")
TRIPLES = (("CaNa34", "CaCa34", "NaNa34"), ("CaMg32", "CaCa32", "MgMg32"))
CASES = [a for triple in TRIPLES for a in triple] + list(BINARY)
# Conversion of a pressure-volume term (GPa * Angstrom^3) to eV.
EV_A3_IN_GPA = 160.2176634


def p_target(case):
    if case in BINARY:
        return BINARY[case][0]
    return 350 if case.endswith("32") else 300


def compositions(case):
    if case == "H3S":
        return {"H": 3, "S": 1}
    if case == "LaH10":
        return {"La": 1, "H": 10}
    a, b, h = re.fullmatch(r"([A-Z][a-z]?)([A-Z][a-z]?)(\d+)", case).groups()
    result = {"Li": 4, "H": int(h), a: 1}
    result[b] = result.get(b, 0) + 1
    return result


def enthalpy(energy, volume, pressure):
    return energy + volume * pressure / EV_A3_IN_GPA


def mixing(rows):
    """Verify stoichiometry at fixed pressure before taking energy differences."""
    a, b, c = rows
    symbols = [compositions(r["case"]) for r in rows]
    elements = set().union(*symbols)
    if not all(
        2 * symbols[0].get(e, 0) == symbols[1].get(e, 0) + symbols[2].get(e, 0)
        for e in elements
    ):
        raise ValueError("Unbalanced reaction")
    for key in ("target_GPa", "atoms", "method"):
        if len({r[key] for r in rows}) != 1:
            raise ValueError(f"Different {key}")
    diff = a["enthalpy_eV"] - (b["enthalpy_eV"] + c["enthalpy_eV"]) / 2
    return 1000 * diff / a["atoms"]


def snapshot(src, dst, names):
    dst.mkdir(exist_ok=True, parents=True)
    for name in names:
        out = src / (name + ".out")
        if "JOB DONE." not in out.read_text():
            raise ValueError(f"Unfinished {out}")
        shutil.copyfile(src / (name + ".in"), dst / (name + ".in"))
        (dst / (name + ".out.gz")).write_bytes(gzip.compress(out.read_bytes(), mtime=0))


def geometry(path, case, method, relaxation):
    log = path.read_text()
    if "JOB DONE." not in log or "convergence NOT achieved" in log:
        raise ValueError(f"Incomplete job {path}")
    a = relaxed(path) if relaxation else read(path, format="espresso-out")
    if a.symbols.formula.count() != compositions(case):
        raise ValueError(f"Unexpected formula for {case}")
    target = p_target(case)
    pressure = -np.mean(a.get_stress()[:3]) * EV_A3_IN_GPA
    if relaxation and abs(pressure - target) > 1:
        raise ValueError("Pressure mismatch")
    energy = a.get_potential_energy()
    volume = a.get_volume()
    sg = spglib.get_spacegroup(
        (a.cell, a.get_scaled_positions(), a.numbers), symprec=1e-3
    )
    row = {
        "case": case,
        "method": method,
        "atoms": len(a),
        "target_GPa": target,
        "calculated_GPa": pressure,
        "spacegroup": sg,
        "irreducible_k": int(re.findall(r"number of k points=\s*(\d+)", log)[-1]),
        "energy_eV": energy,
        "volume_A3": volume,
        "enthalpy_eV": enthalpy(energy, volume, target),
        "max_abs_force_component_eV_A": float(np.abs(a.get_forces()).max()),
        "min_HH_A": distances(a)[1],
    }
    return a, row


def process_one(root, case, dest):
    dst = dest / case
    dst.mkdir(exist_ok=True, parents=True)
    binary = case in BINARY
    src = root / ("electronic-" + case)
    dense_k = 16 if binary else 10
    dense = root / (f"dense{dense_k}-" + case)
    mesh = BINARY[case][1] if binary else 5
    geo = []
    if not binary:
        for folder, method, relaxing in [
            (root / case, "USPP3", True),
            (root / ("energy6-" + case), "USPP6", False),
        ]:
            atoms, row = geometry(folder / "pw.out", case, method, relaxing)
            if relaxing:
                write(dst / "relaxed.cif", atoms)
                shutil.copyfile(folder / "start.cif", dst / "start.cif")
            snapshot(folder, dst / method, ["pw"])
            geo.append(row)
    a, g = geometry(src / "pw.out", case, "NC" + str(mesh), binary)
    if binary:
        write(dst / "relaxed.cif", a)
    geo.append(g)
    snapshot(src, dst / "electronic", ["pw", "pp", "pdos"])
    coarse = raw_state(src)
    if coarse["n"] != len(a) or coarse["nh"] != compositions(case)["H"]:
        raise ValueError("Unexpected number of projectors")
    base = descriptor(**coarse)
    np.savez_compressed(dst / "coarse.npz", **coarse)
    bonding = [dict(case=case, mesh=mesh, shifted=False, **base)]
    if binary or case in [t[0] for t in TRIPLES]:
        snapshot(dense, dst / "dense", ["pw", "pdos"])
        fine = raw_state(dense, read_elf=False)
        if fine["n"] != coarse["n"] or fine["nh"] != coarse["nh"]:
            raise ValueError("Projector count changed")
        refined = descriptor(
            **fine, elf=coarse["elf"], thresholds=(base["phi"], base["phi_diagonal"])
        )
        np.savez_compressed(dst / "dense.npz", **fine)
        bonding.append(dict(case=case, mesh=dense_k, shifted=True, **refined))
    print(
        case,
        g["spacegroup"],
        [round(float(r["index_K"]), 1) for r in bonding],
        flush=True,
    )
    return geo, bonding


def save_table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare_cubic(root, dest, geometry_rows):
    compares = []
    for case, number in CUBIC.items():
        for m, key in [("USPP3", "cubic-"), ("USPP6", "cubic6-")]:
            src = root / (key + case)
            folder = dest / case / ("cubic_" + m)
            a, row = geometry(src / "pw.out", case, m, key == "cubic-")
            if not row["spacegroup"].endswith(f"({number})"):
                raise ValueError(f"{case} lost cubic symmetry")
            snapshot(src, folder, ["pw"])
            if key == "cubic-":
                write(dest / case / "cubic.cif", a)
                shutil.copyfile(src / "start.cif", folder / "start.cif")
            r = next(g for g in geometry_rows if g["case"] == case and g["method"] == m)
            delta = (row["enthalpy_eV"] - r["enthalpy_eV"]) * 1000 / r["atoms"]
            compares.append({**row, "cubic_minus_trigonal_meV_atom": delta})
    return compares


def report(root, dest):
    geometry_rows = []
    bonding_rows = []
    for case in CASES:
        geo, bonding = process_one(root, case, dest)
        geometry_rows += geo
        bonding_rows += bonding
    compar = []
    for triple in TRIPLES:
        for m in ("USPP3", "USPP6", "NC5"):
            rows = [
                next(g for g in geometry_rows if g["method"] == m and g["case"] == c)
                for c in triple
            ]
            delta = mixing(rows)
            compar.append(
                {
                    "mixed": triple[0],
                    "parent_1": triple[1],
                    "parent_2": triple[2],
                    "GPa": rows[0]["target_GPa"],
                    "method": m,
                    "delta_H_meV_atom": delta,
                }
            )
            print(triple[0], m, f"{delta:+.2f} meV/atom")
    cubic_rows = compare_cubic(root, dest, geometry_rows)
    for name, rows in [
        ("geometry", geometry_rows),
        ("electronic", bonding_rows),
        ("mixing", compar),
        ("cubic", cubic_rows),
    ]:
        save_table(dest / (name + ".csv"), rows)
    (dest / "metrics.json").write_text(
        json.dumps(
            {
                "geometry": geometry_rows,
                "electronic": bonding_rows,
                "mixing": compar,
                "cubic": cubic_rows,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    report(args.root, args.out)
