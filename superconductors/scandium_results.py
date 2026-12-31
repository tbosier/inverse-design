"""Check ScYbH18 and SrAuH3 at zero applied pressure against finite phase sets."""

import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import spglib
from ase.io import read, write

from .collect import EV_A3_IN_GPA, RESULTS, snapshot
from .electronic import relaxed
from .hull import phase_lp
from .scandium import (
    CASES,
    CUTOFF,
    FIXED,
    PP,
    PRODUCTS,
    SECONDARY,
    TARGETS,
    label,
    trial,
)
from .verify import get_log
from .zero_results import gap

OUT = RESULTS / "ambient_followup"
ROOT = Path(__file__).resolve().parents[1]
FORMULA = {"Sc": 1, "Yb": 1, "H": 18}
LEADS = TARGETS + ("SrAuH3",)


def nearest(a):
    h = a[a.numbers == 1]
    distances = h.get_all_distances(mic=True)[np.triu_indices(len(h), 1)]
    return {
        "min_HH_A": float(distances.min()),
        "contacts_below_0.9_A": int((distances < 0.90).sum()),
    }


def details(a):
    return {
        "volume_A3": float(a.get_volume()),
        "energy_eV_cell": float(a.get_potential_energy()),
        "stress_pressure_GPa": float(-np.mean(a.get_stress()[:3]) * EV_A3_IN_GPA),
        "max_atomic_force_eV_A": float(np.linalg.norm(a.get_forces(), axis=1).max()),
        "space_group": spglib.get_spacegroup(
            (a.cell, a.get_scaled_positions(), a.numbers), symprec=1e-3
        ),
    }


def check_conditions(folder, log, name, stage):
    tag = label(name, stage)
    final = log.rsplit("iteration #", 1)[-1]
    if (
        "convergence has been achieved" not in final
        or "eigenvalues not converged" in final
    ):
        raise ValueError(f"Unconverged final electronic iteration for {tag}")
    for field, expected in (
        ("kinetic-energy cutoff", CUTOFF[stage]),
        ("charge density cutoff", CUTOFF[stage] * 8),
    ):
        actual = float(re.search(field + r"\s*=\s*([\d.]+)", log)[1])
        if actual != expected:
            raise ValueError(f"Wrong {field} for {tag}")
    if stage == 0:
        parameters = (folder / "pw.in").read_text()
        pressure = re.search(r"\bpress\s*=\s*([-\d.]+)", parameters)
        if not pressure or float(pressure[1]) != 0:
            raise ValueError(f"Wrong external pressure for {tag}")
    if any(PP[e][0] not in log for e in set(trial(name).symbols)):
        raise ValueError(f"Unexpected pseudopotential in {tag}")


def score(energies):
    """Use cell energies and independently check simple decomposition reactions."""
    references = {
        name: (trial(name).symbols.formula.count(), energies[name])
        for name in PRODUCTS + SECONDARY
        if name not in LEADS
    }
    # Stoichiometric coefficients multiply cell energies. The orthorhombic
    # hydride cells contain four formula units and the alloy cell contains two.
    sc_channels = {
        "fluorite": {"ScH2": 1, "YbH2": 1, "H2": 7},
        "orthorhombic": {"ScH2": 1, "YbH2-Pnma": 0.25, "H2": 7},
    }
    sr_channels = {
        "fluorite": {"SrH2": 1, "Au": 1, "H2": 0.5},
        "orthorhombic": {"SrH2-Pnma": 0.25, "Au": 1, "H2": 0.5},
        "B2_alloy": {"SrAu": 1, "H2": 1.5},
        "KHg2_type_alloy": {"SrH2-Pnma": 0.125, "SrAu2": 0.25, "H2": 1},
    }
    result = {}
    for name in LEADS:
        formula = trial(name).symbols.formula.count()
        lp = phase_lp(formula, energies[name], references)
        direct = {}
        channels = sc_channels if name in TARGETS else sr_channels
        for channel, weights in channels.items():
            atoms = {}
            for k, v in weights.items():
                for e, n in references[k][0].items():
                    atoms[e] = atoms.get(e, 0) + v * n
            if atoms != formula:
                raise ValueError(f"Unbalanced reaction {name} {channel}")
            mixture = sum(v * energies[k] for k, v in weights.items())
            direct[channel] = 1000 * (energies[name] - mixture) / sum(formula.values())
            if lp["excess_meV_atom"] < direct[channel] - 1e-6:
                raise ArithmeticError(f"LP missed the {name} {channel} channel")
        result[name] = {"selected_reactions_meV_atom": direct, **lp}
    return result


def model_estimate():
    path = ROOT / "quantum" / "search_results" / "generated.csv.gz"
    with gzip.open(path, "rt") as f:
        row = next(
            r
            for r in csv.DictReader(f)
            if r["formula"] == "ScYbH18" and float(r["GPa"]) == 0
        )
    return {
        k: (row[k] if k == "nearest_formula" else float(row[k]))
        for k in (
            "GPa",
            "predicted_K",
            "score_K",
            "nearest_formula",
            "nearest_GPa",
            "without_nearest_family_K",
        )
    }


def evaluate(out=OUT, root=None):
    stages = {}
    relaxed_cells = {}
    with TemporaryDirectory() as tmp:
        for stage, cutoff in enumerate(CUTOFF):
            cells = {}
            for name in CASES:
                tag = label(name, stage)
                if stage == 0 and name in FIXED:
                    relaxed_cells[name] = trial(name)
                    continue
                folder = out / tag
                if root:
                    snapshot(root / tag, folder, ["pw"])
                log = get_log(folder)
                file = Path(tmp) / "pw.out"
                file.write_text(log)
                check_conditions(folder, log, name, stage)
                if stage == 0:
                    a = relaxed(file)
                    relaxed_cells[name] = a
                else:
                    a = read(file, format="espresso-out")
                    baseline = relaxed_cells[name]
                    np.testing.assert_array_equal(a.numbers, baseline.numbers)
                    np.testing.assert_allclose(a.cell, baseline.cell, atol=2e-5)
                    np.testing.assert_allclose(
                        a.positions, baseline.positions, atol=2e-5
                    )
                if a.symbols.formula.count() != trial(name).symbols.formula.count():
                    raise ValueError(f"Wrong composition in {tag}")
                info = details(a)
                if name in LEADS:
                    info.update(nearest(a))
                    if stage:
                        info["bands"] = gap(file)
                    if stage == 0:
                        info["start"] = details(
                            read(file, index=0, format="espresso-out")
                        )
                        cif = out / (name + ".cif")
                        if root:
                            write(cif, a)
                        saved = read(cif, format="cif")
                        np.testing.assert_array_equal(saved.numbers, a.numbers)
                        np.testing.assert_allclose(
                            saved.get_all_distances(mic=True),
                            a.get_all_distances(mic=True),
                            atol=1e-5,
                        )
                cells[name] = info
            entry = {"ecutwfc_Ry": cutoff, "cells": cells}
            if stage:
                entry["comparison"] = score(
                    {name: r["energy_eV_cell"] for name, r in cells.items()}
                )
            stages[str(stage)] = entry
    return {
        "formulas": {"hex": "ScYbH18", "cubic": "ScYbH18", "SrAuH3": "SrAuH3"},
        "external_target_GPa": 0,
        "ScYbH18_formula_model": model_estimate(),
        "SrAuH3_HTSC_2025_K": json.loads((out / "pressure_audit.json").read_text())[
            "HTSC_2025"
        ]["SrAuH3_K"],
        "stages": stages,
    }


def render(out=OUT):
    """Build a standalone report from the archived outputs."""
    data = {
        key: json.loads((out / (key + ".json")).read_text())
        for key in ["analysis", "pressure_audit", "published_frontier"]
    }
    data["structures"] = {name: (out / (name + ".cif")).read_text() for name in LEADS}
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("ambient_template.html").read_text()
    (out / "report.html").write_text(template.replace("__DATA__", payload))


def check_report(actual, expected):
    """Allow small numerical variations from BLAS and solver implementations."""
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Different fields in the recorded calculation")
        for key in expected:
            check_report(actual[key], expected[key])
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-8)
    elif actual != expected:
        raise ValueError(f"Expected {expected}, got {actual}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--archive",
        type=Path,
        help="Copy completed calculations, otherwise verify committed results",
    )
    cli.add_argument("--render", action="store_true", help="Rebuild the offline report")
    args = cli.parse_args()
    report = evaluate(root=args.archive)
    result = OUT / "analysis.json"
    if args.archive:
        result.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        check_report(report, json.loads(result.read_text()))
    if args.render:
        render()
    for key in ("1", "2"):
        stage = report["stages"][key]
        for tag, row in stage["comparison"].items():
            print(
                tag,
                stage["ecutwfc_Ry"],
                round(row["excess_meV_atom"], 3),
                "meV/atom",
                row["weights"],
            )


if __name__ == "__main__":
    main()
