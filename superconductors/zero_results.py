"""Assess the ambient trial against simple decomposition channels and band gaps."""

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import spglib
from ase.io import read, write

from .ambient import PRODUCTS, REFERENCES, reference
from .collect import EV_A3_IN_GPA, RESULTS, compositions, save_table, snapshot
from .electronic import relaxed
from .hull import phase_lp

STAGE = {"CaMg32": 3, "CaNa34": 3}


def check_balance(case):
    counts = Counter()
    for tag, number in PRODUCTS[case].items():
        for k, n in reference(tag).symbols.formula.count().items():
            counts[k] += n * number
    if counts != compositions(case):
        raise ValueError(f"Unbalanced decomposition for {case}")


def decomposition(case, energies):
    check_balance(case)
    competing = sum(energies[t] * n for t, n in PRODUCTS[case].items())
    return (energies[case] - competing) * 1000 / sum(compositions(case).values())


def gap(path):
    """Nonmagnetic, spin-degenerate Kohn–Sham band overlap at integer filling."""
    log = path.read_text()
    if "JOB DONE." not in log or "convergence NOT achieved" in log:
        raise ValueError(path)
    a = read(path, format="espresso-out")
    ne = float(re.findall(r"number of electrons\s*=\s*([0-9.]+)", log)[-1])
    if not ne.is_integer():
        raise ValueError("Expected integer filling")
    size = len(a.calc.get_ibz_k_points())
    eig = np.array([a.calc.get_eigenvalues(k) for k in range(size)])
    if eig.ndim != 2 or np.any(np.diff(eig, axis=1) < -1e-5):
        raise ValueError("Band order")
    # For odd filling the same band is partially occupied.
    valence = (int(ne) - 1) // 2
    conduction = int(ne) // 2
    lower_bound = float(eig[:, conduction].min())
    upper_bound = float(eig[:, valence].max())
    return {
        "electrons": int(ne),
        "irreducible_k": size,
        "fermi_eV": float(a.calc.get_fermi_level()),
        "valence_max_eV": upper_bound,
        "conduction_min_eV": lower_bound,
        "sampled_gap_eV": max(0.0, lower_bound - upper_bound),
    }


def read_trial(path, tag, relax):
    log = path.read_text()
    if "JOB DONE." not in log or "convergence NOT achieved" in log:
        raise ValueError(path)
    a = relaxed(path) if relax else read(path, format="espresso-out")
    counts = (
        compositions(tag) if tag in PRODUCTS else reference(tag).symbols.formula.count()
    )
    if a.symbols.formula.count() != counts:
        raise ValueError(f"Wrong composition {tag}")
    spacegroup = spglib.get_spacegroup(
        (a.cell, a.get_scaled_positions(), a.numbers), symprec=0.001
    )
    hh = None
    if tag in PRODUCTS:
        h = a[[i for i, z in enumerate(a.numbers) if z == 1]]
        hh = float((h.get_all_distances(mic=True) + np.eye(len(h)) * 100).min())
    return a, {
        "case": tag,
        "energy_eV": float(a.get_potential_energy()),
        "volume_A3": a.get_volume(),
        "pressure_GPa": float(-np.mean(a.get_stress()[:3]) * EV_A3_IN_GPA),
        "max_force_component_eV_A": float(np.abs(a.get_forces()).max()),
        "spacegroup": spacegroup,
        "min_HH_A": hh,
        "H_pairs_below_0p9_A": int(
            np.sum((h.get_all_distances(mic=True) + np.eye(len(h)) * 100) < 0.90) // 2
        )
        if tag in PRODUCTS
        else None,
        "pressure_within_0p2_GPa": bool(
            abs(np.mean(a.get_stress()[:3]) * EV_A3_IN_GPA) <= 0.2
        )
        if tag in PRODUCTS
        else None,
    }


def evaluate(get_file, out=None):
    rows = []
    bands = []
    comparisons = []
    for case in PRODUCTS:
        path = get_file(case, "dense")
        bands.append(
            dict(
                case=case,
                target_GPa=300 if case == "CaNa34" else 350,
                mesh=10,
                **gap(path),
            )
        )
    for prefix, cutoff, k in [("zero", 72, 2), ("check", 96, 4)]:
        energies = {}
        for tag in (*REFERENCES, *PRODUCTS):
            p = get_file(tag, prefix)
            a, row = read_trial(p, tag, tag == "CaMg32" and prefix == "zero")
            if out:
                folder = out / tag / prefix
                snapshot(p.parent, folder, ["pw"])
                if tag in PRODUCTS and prefix == "zero":
                    write(out / tag / "ambient.cif", a)
                    (folder / "start.cif").write_bytes(
                        (p.parent / "start.cif").read_bytes()
                    )
            if tag in PRODUCTS:
                bands.append(dict(case=tag, target_GPa=0, mesh=k, **gap(p)))
            energies[tag] = row["energy_eV"]
            rows.append(dict(cutoff_Ry=cutoff, **row))
        for case in PRODUCTS:
            competitors = {
                t: (reference(t).symbols.formula.count(), energies[t])
                for t in REFERENCES
            }
            lp = phase_lp(compositions(case), energies[case], competitors)
            direct = decomposition(case, energies)
            if lp["excess_meV_atom"] < direct - 1e-6:
                raise ArithmeticError("HiGHS lost the simple decomposition")
            comparisons.append(
                {
                    "case": case,
                    "cutoff_Ry": cutoff,
                    "simple_reaction_meV_atom": direct,
                    **lp,
                }
            )
    return {"geometry": rows, "bands": bands, "decomposition": comparisons}


def collect(root, out=RESULTS):
    def path(tag, kind):
        prefix = "dense10" if kind == "dense" else kind
        if tag in STAGE and kind != "dense":
            prefix += str(STAGE[tag])
        return root / (prefix + "-" + tag) / "pw.out"

    # Preserve earlier geometries as provenance, including both
    # intentionally interrupted Na relaxations, without scoring them.
    for tag, n in STAGE.items():
        for stage in range(1, n):
            suffix = str(stage) if stage > 1 else ""
            src = root / ("zero" + suffix + "-" + tag)
            folder = out / tag / ("initial-" + str(stage))
            snapshot(src, folder, ["pw"])
            (folder / "start.cif").write_bytes((src / "start.cif").read_bytes())
    data = evaluate(path, out)
    for name, rows in data.items():
        save_table(out / ("ambient_" + name + ".csv"), rows)
    (out / "ambient.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    for row in data["decomposition"]:
        print(
            row["case"],
            row["cutoff_Ry"],
            round(row["excess_meV_atom"], 2),
            row["weights"],
        )


def verify(out=RESULTS):
    with TemporaryDirectory() as temp:

        def archived(tag, kind):
            p = Path(temp) / "pw.out"
            p.write_bytes(
                gzip.decompress((out / tag / kind / "pw.out.gz").read_bytes())
            )
            return p

        replay = evaluate(archived)
    expected = json.loads((out / "ambient.json").read_text())
    for key, rows in replay.items():
        if len(expected[key]) != len(rows):
            raise ValueError(key)
        for actual, record in zip(rows, expected[key]):
            for col, v in actual.items():
                if isinstance(v, (float, int)):
                    np.testing.assert_allclose(record[col], v, rtol=1e-9, atol=1e-8)
                elif v != record[col]:
                    raise ValueError(col)
    print("Verified zero-pressure trial energies, reaction balance and band gaps.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        collect(Path(sys.argv[1]))
    else:
        verify()
